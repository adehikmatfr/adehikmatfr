#!/usr/bin/env python3
"""Generate dark_mode.svg / light_mode.svg: neofetch-style profile card with an ASCII face.

Usage:
    python generate_profile.py                 # procedural placeholder face
    python generate_profile.py --photo me.jpg --relief   # best: plain-bg photo -> 3D relief
    python generate_profile.py --photo me.jpg --3d   # generic 3D-shaded bust (pip install pillow numpy)
"""
import argparse
import math
from html import escape

COLS, ROWS = 96, 58
ART_FONT, ART_LH, CELL_W = 7, 7.8, 3.85  # px; cell ~1:2 like a terminal -> art block ~370x452
RAMP = " .:-=+*#%@"  # light -> dense (monotonic, so shapes read as shading)

INFO = [
    ("title", "adehikmatfr@github"),
    ("rule", ""),
    ("kv", "OS", "Bandung, West Java, Indonesia"),
    ("kv", "Uptime", "5+ years shipping backends"),
    ("kv", "Host", "PT Natada Solusi Teknologi"),
    ("kv", "Kernel", "Backend Engineer"),
    ("kv", "IDE", "VS Code, GoLand, Neovim"),
    ("blank",),
    ("kv", "Lang.Go", "Golang, Node.js, TypeScript, PHP, .NET"),
    ("kv", "Lang.Real", "Indonesian, English"),
    ("kv", "Stack", "PostgreSQL, Redis, RabbitMQ, Pub/Sub"),
    ("kv", "Infra", "GCP, AWS S3, Docker, OpenTelemetry"),
    ("blank",),
    ("kv", "Focus", "Distributed systems, Clean Architecture"),
    ("kv", "Hobbies", "Guitar, singing, music"),
    ("blank",),
    ("section", "Contact"),
    ("rule", ""),
    ("kv", "Email", "adehikmatfr@gmail.com"),
    ("kv", "LinkedIn", "adehikmat"),
    ("kv", "Instagram", "@adehikmat_fr"),
    ("kv", "Threads", "@adehikmat_fr"),
]

THEMES = {
    "dark": dict(bg="#0d1117", border="#30363d", art="#8b949e", rule="#484f58",
                 title="#58a6ff", key="#ffa657", val="#c9d1d9"),
    "light": dict(bg="#ffffff", border="#d0d7de", art="#57606a", rule="#afb8c1",
                  title="#0969da", key="#bc4c00", val="#24292f"),
}


def procedural_face():
    """Brightness grid (0 = light bg, 1 = dark) of a stylised head & shoulders."""
    grid = [[0.0] * COLS for _ in range(ROWS)]
    cx = COLS / 2
    for y in range(ROWS):
        for x in range(COLS):
            nx = (x - cx) / (COLS * 0.5)       # -1..1
            ny = (y / ROWS) * 2 - 1            # -1..1
            v = 0.0
            # head: ellipse, shaded darker toward the edge
            hx, hy = nx / 0.42, (ny + 0.22) / 0.58
            d = hx * hx + hy * hy
            if d < 1:
                v = 0.30 + 0.35 * d
                if nx > 0.05:                  # light from the left
                    v += 0.12 * (nx / 0.42)
            # hair cap
            if d < 1.05 and ny < -0.52 + 0.12 * math.cos(nx * 6):
                v = 0.85
            # shoulders
            sy = (ny - 0.78) / 0.42
            sx = nx / 0.95
            if sx * sx + sy * sy < 1 and ny > 0.45:
                v = max(v, 0.45 + 0.25 * abs(sx))
            # neck
            if abs(nx) < 0.15 and 0.30 < ny < 0.55:
                v = max(v, 0.50)
            # eyes + brows
            for ex in (-0.17, 0.17):
                if ((nx - ex) / 0.08) ** 2 + ((ny + 0.20) / 0.035) ** 2 < 1:
                    v = 1.0
                if abs(nx - ex) < 0.11 and abs(ny + 0.30) < 0.02:
                    v = 0.9
            # nose
            if abs(nx) < 0.035 and -0.15 < ny < 0.05:
                v = 0.62
            if abs(nx) < 0.09 and abs(ny - 0.07) < 0.025:
                v = 0.78
            # smile
            if abs(nx) < 0.17 and abs(ny - (0.22 + 0.5 * nx * nx)) < 0.022:
                v = 0.95
            grid[y][x] = min(v, 1.0)
    return grid


def photo_face(path, crop=None, gamma=0.9, detail=1.2):
    """Return a brightness grid (0 = black, 1 = white), None outside the face mask.
    crop = (left, top, right, bottom) in px. Tone is stretched using face pixels only."""
    from PIL import Image, ImageFilter, ImageOps
    img = Image.open(path).convert("L")
    if crop:
        img = img.crop(crop)
    # local contrast: base tone + high-pass (image minus heavy blur) so eyes/brows/nose/lips pop
    base = img.filter(ImageFilter.GaussianBlur(2))
    blur = img.filter(ImageFilter.GaussianBlur(img.width / 10))
    hp = Image.eval(Image.merge("L", [base]), lambda v: v)  # copy
    bp, bl = base.load(), blur.load()
    hp_px = hp.load()
    for yy in range(img.height):
        for xx in range(img.width):
            v = bp[xx, yy] + detail * (bp[xx, yy] - bl[xx, yy])
            hp_px[xx, yy] = int(min(max(v, 0), 255))
    img = hp.resize((COLS, ROWS), Image.Resampling.LANCZOS)  # chars are ~2x taller than wide
    px = img.load()
    cells = {}
    for y in range(ROWS):
        for x in range(COLS):
            ex, ey = (x + 0.5) / COLS * 2 - 1, (y + 0.5) / ROWS * 2 - 1
            if ex * ex / 0.92 + ey * ey / 1.0 <= 1:  # elliptical mask: drop busy background
                cells[(x, y)] = float(px[x, y])
    vals = sorted(cells.values())
    lo, hi = vals[int(len(vals) * 0.03)], vals[int(len(vals) * 0.97)]
    grid = [[None] * COLS for _ in range(ROWS)]
    for (x, y), v in cells.items():
        n = min(max((v - lo) / (hi - lo or 1), 0.0), 1.0)
        grid[y][x] = n ** gamma
    return grid


def to_lines(grid, invert=False, floor=0.17):
    """Brightness grid -> text rows. `floor` keeps every cell inside the silhouette from rendering
    as a blank, otherwise lit areas look like holes and the head seems narrower than it is."""
    def ch(v):
        if v is None:
            return " "
        d = (1 - v) if invert else v
        d = floor + (1 - floor) * d
        return RAMP[min(int(d * len(RAMP)), len(RAMP) - 1)]
    return ["".join(ch(v) for v in row) for row in grid]


def render(lines, t):
    W, H = 940, 500
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="Consolas, Menlo, \'DejaVu Sans Mono\', monospace" font-size="13px">',
        f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="10" fill="{t["bg"]}" stroke="{t["border"]}"/>',
        f'<text x="25" y="30" fill="{t["art"]}" font-size="{ART_FONT}px" xml:space="preserve">',
    ]
    for i, ln in enumerate(lines):
        # textLength pins each line's width, so proportions don't change with the viewer's monospace font
        out.append(f'<tspan x="25" y="{30 + i * ART_LH:.1f}" textLength="{len(ln) * CELL_W:.1f}" lengthAdjust="spacing">{escape(ln)}</tspan>')
    out.append("</text>")
    out.append(f'<text x="440" y="35" fill="{t["val"]}" xml:space="preserve">')
    y = 35
    for item in INFO:
        kind = item[0]
        if kind == "title":
            out.append(f'<tspan x="440" y="{y}" fill="{t["title"]}" font-weight="bold">{escape(item[1])}</tspan>')
        elif kind == "section":
            out.append(f'<tspan x="440" y="{y}" fill="{t["title"]}" font-weight="bold">- {escape(item[1])} </tspan>')
        elif kind == "rule":
            out.append(f'<tspan x="440" y="{y}" fill="{t["rule"]}">{"─" * 42}</tspan>')
        elif kind == "kv":
            k, v = item[1], item[2]
            dots = "." * max(2, 12 - len(k))
            out.append(
                f'<tspan x="440" y="{y}" fill="{t["key"]}">{escape(k)}</tspan>'
                f'<tspan fill="{t["rule"]}">:{dots} </tspan>'
                f'<tspan fill="{t["val"]}">{escape(v)}</tspan>'
            )
        y += 20 if kind != "blank" else 10
    out.append("</text></svg>")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo")
    ap.add_argument("--relief", action="store_true", help="bas-relief 3D from a plain-background photo (best quality)")
    ap.add_argument("--3d", dest="three_d", action="store_true", help="3D-shaded head/neck/shoulders (uses --photo as texture)")
    ap.add_argument("--crop", help="left,top,right,bottom in px, e.g. 95,0,345,325")
    args = ap.parse_args()
    crop = tuple(int(n) for n in args.crop.split(",")) if args.crop else None
    # procedural grid is "darkness"; photo grid is brightness
    if args.relief:
        import head3d
        args.three_d = True  # lit = dense on dark theme, inverted on light
        grids = {n: head3d.photo_relief_grid(args.photo, COLS, ROWS, relief=0.6, strength=6.0, blur=0.005, gamma=gm)
                 for n, gm in (("dark", 0.6), ("light", 1.0))}  # dark theme needs brighter tones
        grid = None
    elif args.three_d:
        import head3d
        grid = head3d.head_grid(args.photo, COLS, ROWS)
    else:
        grid = photo_face(args.photo, crop) if args.photo else procedural_face()
    for name, t in THEMES.items():
        # photo: dark areas (hair, eyes, brows, lips) = dense glyphs, so features read in both themes
        invert = (name == "light") if args.three_d else (True if args.photo else (name == "dark"))
        lines = to_lines(grids[name] if args.relief else grid, invert=invert)
        with open(f"{name}_mode.svg", "w", encoding="utf-8") as f:
            f.write(render(lines, t))
        print("wrote", f"{name}_mode.svg")


if __name__ == "__main__":
    main()
