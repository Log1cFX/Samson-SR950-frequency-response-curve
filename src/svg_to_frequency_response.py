#!/usr/bin/env python3
r"""
svg_to_frequency_response.py

Convert an SVG trace of a headphone frequency-response curve (e.g. the Samson
SR950 documentation plot) into a digital, sampled text file.

Output format: one sample per line, three space-separated columns:

    frequency_Hz  SPL_dB  0

The SVG is expected to contain:
  * one thick <path> (the largest stroke-width)  -> the response curve
  * several thin, horizontal <path>s             -> the dB reference gridlines

Calibration
-----------
X axis: logarithmic frequency. The curve's own horizontal extent is anchored to
        [--fmin, --fmax] (default 20 Hz .. 20 kHz).
Y axis: linear dB. A least-squares line is fitted through the detected gridlines,
        whose vertical positions map (top..bottom) to [--db-top .. --db-bottom]
        (default +5 .. -5 dB). The output SPL is `--baseline + relative_dB`, where
        --baseline (default 90) is the level of the 0 dB line.

Pure standard library, no third-party dependencies.

Examples
--------
    python svg_to_frequency_response.py
    python svg_to_frequency_response.py --baseline 100
    python svg_to_frequency_response.py --spacing linear --samples 2000
"""

import argparse
import bisect
import math
import sys
import re
import xml.etree.ElementTree as ET


DEFAULT_SVG = r"C:\Users\raffi\Downloads\svgviewer-output.svg"
DEFAULT_OUT = r"C:\Users\raffi\Desktop\AI workspace\samson_sr950_frequency_response.txt"


# ---------------------------------------------------------------------------
# SVG path parsing / flattening
# ---------------------------------------------------------------------------

# One token: either a command letter, or a number (incl. .5, -3, 1e-2, etc.)
_TOKEN_RE = re.compile(
    r'([MmLlHhVvCcSsQqTtAaZz])|([-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?)'
)


def tokenize_path(d):
    """Yield ('cmd', letter) or ('num', float) tokens from an SVG path 'd' string."""
    for m in _TOKEN_RE.finditer(d):
        if m.group(1) is not None:
            yield ('cmd', m.group(1))
        else:
            yield ('num', float(m.group(2)))


def flatten_path(d, bezier_steps=200):
    """
    Convert an SVG path 'd' string into a flat list of (x, y) points.

    Supports M/L/H/V/C/S (and their lowercase relative variants) plus Z, which
    covers everything this kind of traced plot uses. Cubic beziers are sampled
    at `bezier_steps` evenly spaced t-values; straight segments contribute their
    endpoint (piecewise-linear interpolation fills the rest downstream).
    """
    tokens = list(tokenize_path(d))
    i = 0
    n = len(tokens)

    def next_num():
        nonlocal i
        val = tokens[i][1]
        i += 1
        return val

    points = []
    cx = cy = 0.0            # current point
    sx = sy = 0.0            # subpath start (for Z)
    prev_ctrl = None         # previous cubic control point (for S smoothing)
    prev_cmd_upper = None
    cmd = None

    def add(x, y):
        points.append((x, y))

    def cubic(p0, p1, p2, p3):
        for s in range(1, bezier_steps + 1):
            t = s / bezier_steps
            mt = 1.0 - t
            a = mt * mt * mt
            b = 3 * mt * mt * t
            c = 3 * mt * t * t
            e = t * t * t
            add(a * p0[0] + b * p1[0] + c * p2[0] + e * p3[0],
                a * p0[1] + b * p1[1] + c * p2[1] + e * p3[1])

    while i < n:
        tok_type, tok_val = tokens[i]
        if tok_type == 'cmd':
            cmd = tok_val
            i += 1
        else:
            # A number where a command is expected => implicit repeat of the
            # previous command (with M/m degrading to L/l per the SVG spec).
            if cmd is None:
                raise ValueError("Path data starts with a number, no command.")
            if cmd == 'M':
                cmd = 'L'
            elif cmd == 'm':
                cmd = 'l'

        rel = cmd.islower()
        c = cmd.upper()

        if c == 'M':
            x = next_num(); y = next_num()
            if rel:
                x += cx; y += cy
            cx, cy = x, y
            sx, sy = x, y
            add(cx, cy)
            prev_ctrl = None
        elif c == 'L':
            x = next_num(); y = next_num()
            if rel:
                x += cx; y += cy
            cx, cy = x, y
            add(cx, cy)
            prev_ctrl = None
        elif c == 'H':
            x = next_num()
            if rel:
                x += cx
            cx = x
            add(cx, cy)
            prev_ctrl = None
        elif c == 'V':
            y = next_num()
            if rel:
                y += cy
            cy = y
            add(cx, cy)
            prev_ctrl = None
        elif c == 'C':
            x1 = next_num(); y1 = next_num()
            x2 = next_num(); y2 = next_num()
            x = next_num();  y = next_num()
            if rel:
                x1 += cx; y1 += cy
                x2 += cx; y2 += cy
                x += cx;  y += cy
            cubic((cx, cy), (x1, y1), (x2, y2), (x, y))
            prev_ctrl = (x2, y2)
            cx, cy = x, y
        elif c == 'S':
            x2 = next_num(); y2 = next_num()
            x = next_num();  y = next_num()
            if rel:
                x2 += cx; y2 += cy
                x += cx;  y += cy
            if prev_cmd_upper in ('C', 'S') and prev_ctrl is not None:
                x1 = 2 * cx - prev_ctrl[0]
                y1 = 2 * cy - prev_ctrl[1]
            else:
                x1, y1 = cx, cy
            cubic((cx, cy), (x1, y1), (x2, y2), (x, y))
            prev_ctrl = (x2, y2)
            cx, cy = x, y
        elif c == 'Z':
            cx, cy = sx, sy
            add(cx, cy)
            prev_ctrl = None
        else:
            raise ValueError(f"Unsupported path command: {cmd!r}")

        prev_cmd_upper = c

    return points


def load_paths(svg_path):
    """Return a list of (stroke_width, d) for every <path> in the SVG."""
    tree = ET.parse(svg_path)
    root = tree.getroot()
    paths = []
    for el in root.iter():
        tag = el.tag.split('}')[-1]          # strip XML namespace
        if tag != 'path':
            continue
        d = el.get('d')
        if not d:
            continue
        sw_raw = el.get('stroke-width')
        try:
            sw = float(sw_raw) if sw_raw is not None else 0.0
        except ValueError:
            sw = 0.0
        paths.append((sw, d))
    return paths


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def linspace(a, b, n):
    if n <= 1:
        return [a]
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def fit_linear(xs, ys):
    """Least-squares fit y = a*x + b; returns (a, b)."""
    n = len(xs)
    Sx = sum(xs)
    Sy = sum(ys)
    Sxx = sum(x * x for x in xs)
    Sxy = sum(x * y for x, y in zip(xs, ys))
    denom = n * Sxx - Sx * Sx
    if denom == 0:
        raise ValueError("Cannot fit calibration line (degenerate gridlines).")
    a = (n * Sxy - Sx * Sy) / denom
    b = (Sy - a * Sx) / n
    return a, b


def build_interpolator(points):
    """
    Given curve points, return (xs, ys) sorted and de-duplicated by x, ready for
    piecewise-linear interpolation. The curve is treated as a function y(x)
    (frequency response), so sorting by x is well-defined; near-vertical wiggles
    that share an x are averaged.
    """
    pts = sorted(points, key=lambda p: p[0])
    xs, ys = [], []
    for x, y in pts:
        if xs and x <= xs[-1] + 1e-9:
            ys[-1] = (ys[-1] + y) / 2.0      # collapse duplicate x
        else:
            xs.append(x)
            ys.append(y)
    return xs, ys


def interp(xs, ys, x):
    """Piecewise-linear interpolation with clamping at the ends."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    j = bisect.bisect_right(xs, x)
    x0, x1 = xs[j - 1], xs[j]
    y0, y1 = ys[j - 1], ys[j]
    if x1 == x0:
        return y0
    t = (x - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument('--svg', default=DEFAULT_SVG, help='Input SVG file.')
    ap.add_argument('--out', default=DEFAULT_OUT, help='Output text file.')
    ap.add_argument('--samples', type=int, default=1000,
                    help='Number of samples to emit (default 1000).')
    ap.add_argument('--baseline', type=float, default=90.0,
                    help='SPL in dB assigned to the 0 dB middle gridline (default 90).')
    ap.add_argument('--fmin', type=float, default=20.0,
                    help='Frequency (Hz) at the left edge of the curve (default 20).')
    ap.add_argument('--fmax', type=float, default=20000.0,
                    help='Frequency (Hz) at the right edge of the curve (default 20000).')
    ap.add_argument('--db-top', type=float, default=5.0,
                    help='dB value of the top gridline (default +5).')
    ap.add_argument('--db-bottom', type=float, default=-5.0,
                    help='dB value of the bottom gridline (default -5).')
    ap.add_argument('--spacing', choices=['log', 'linear'], default='log',
                    help='Sample spacing across frequency (default log).')
    ap.add_argument('--bezier-steps', type=int, default=200,
                    help='Flattening resolution per bezier segment (default 200).')
    args = ap.parse_args(argv)

    if args.samples < 2:
        ap.error("--samples must be >= 2")
    if args.fmin <= 0 or args.fmax <= 0 or args.fmax <= args.fmin:
        ap.error("Require 0 < fmin < fmax")

    # --- read + classify paths -------------------------------------------------
    try:
        paths = load_paths(args.svg)
    except (ET.ParseError, OSError) as exc:
        sys.exit(f"Failed to read SVG '{args.svg}': {exc}")
    if not paths:
        sys.exit("No <path> elements found in SVG.")

    curve_idx = max(range(len(paths)), key=lambda k: paths[k][0])
    curve_d = paths[curve_idx][1]
    grid_ds = [paths[k][1] for k in range(len(paths)) if k != curve_idx]

    # --- curve geometry --------------------------------------------------------
    curve_pts = flatten_path(curve_d, args.bezier_steps)
    if len(curve_pts) < 2:
        sys.exit("Curve path produced too few points.")
    xs_curve = [p[0] for p in curve_pts]
    x_min, x_max = min(xs_curve), max(xs_curve)
    if x_max <= x_min:
        sys.exit("Curve has no horizontal extent.")

    # --- Y calibration: gridlines -> dB (least-squares) ------------------------
    grid_ys = []
    for gd in grid_ds:
        gpts = flatten_path(gd, args.bezier_steps)
        ys = [p[1] for p in gpts]
        if ys and (max(ys) - min(ys)) <= 1.0:        # horizontal reference line
            grid_ys.append(sum(ys) / len(ys))
    grid_ys.sort()                                    # ascending: top .. bottom
    if len(grid_ys) < 2:
        sys.exit("Need at least two horizontal gridlines for dB calibration.")
    db_labels = linspace(args.db_top, args.db_bottom, len(grid_ys))
    a_cal, b_cal = fit_linear(grid_ys, db_labels)

    def rel_db(y):
        return a_cal * y + b_cal

    # --- interpolator + frequency axis ----------------------------------------
    ixs, iys = build_interpolator(curve_pts)
    log_ratio = math.log(args.fmax / args.fmin)

    def freq_to_x(f):
        return x_min + (x_max - x_min) * math.log(f / args.fmin) / log_ratio

    N = args.samples
    if args.spacing == 'log':
        ratio = args.fmax / args.fmin
        freqs = [args.fmin * ratio ** (i / (N - 1)) for i in range(N)]
    else:
        freqs = [args.fmin + (args.fmax - args.fmin) * i / (N - 1) for i in range(N)]

    # --- sample + write --------------------------------------------------------
    lines = []
    spl_min = float('inf')
    spl_max = float('-inf')
    for f in freqs:
        x = freq_to_x(f)
        y = interp(ixs, iys, x)
        spl = args.baseline + rel_db(y)
        spl_min = min(spl_min, spl)
        spl_max = max(spl_max, spl)
        lines.append(f"{f:.2f} {spl:.2f} 0")

    try:
        with open(args.out, 'w', encoding='utf-8') as fh:
            fh.write("\n".join(lines) + "\n")
    except OSError as exc:
        sys.exit(f"Failed to write output '{args.out}': {exc}")

    # --- report ----------------------------------------------------------------
    print(f"Input SVG        : {args.svg}")
    print(f"Curve path       : stroke-width {paths[curve_idx][0]}, "
          f"{len(curve_pts)} flattened points, x in [{x_min:.2f}, {x_max:.2f}]")
    print(f"Gridlines (y)    : {[round(v, 2) for v in grid_ys]} "
          f"-> dB {[round(v, 2) for v in db_labels]}")
    print(f"Y calibration    : dB = {a_cal:.5f}*y + {b_cal:.5f}  "
          f"(middle line reads {rel_db(sorted(grid_ys)[len(grid_ys)//2]):+.3f} dB)")
    print(f"X calibration    : {args.fmin:g} Hz .. {args.fmax:g} Hz, log scale")
    print(f"Baseline (0 dB)  : {args.baseline:g} dB SPL")
    print(f"Spacing          : {args.spacing}, {N} samples")
    print(f"SPL range        : {spl_min:.2f} .. {spl_max:.2f} dB")
    print(f"Output           : {args.out}")
    print(f"  first: {lines[0]}")
    print(f"  last : {lines[-1]}")


if __name__ == '__main__':
    main()
