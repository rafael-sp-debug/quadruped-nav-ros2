"""Title bar, colour key and captions of the README clips, as one transparent PNG that ffmpeg lays over the two views.

    python3 clip_frame.py <uncertainty|people|walk|mapping|navigation> <out.png> --title "..." --speed 2 [--hud hud.csv] [--camera]

The PNG is WIDTH wide: an opaque header (title, speed, colour key drawn with the very shapes used in RViz) and, below
it, a transparent area with a caption on each view. It prints the header height, which make_media.sh needs for the
layout. With --hud it also writes <out.png>.ass: the live numbers as timed subtitles for the card drawn bottom left
of the RViz view. --camera draws the border and caption of the front camera inset in that corner. Fonts: $CLIP_FONTS (a folder with Ubuntu-{R,M,B}.ttf) or DejaVu Sans.
"""
from __future__ import annotations

import argparse
import csv
import math
import os

from PIL import Image, ImageDraw, ImageFont

WIDTH, PANEL_H = 1440, 540
S = 2                                   # drawn at twice the size, then reduced: smooth edges
PAD = 24
BAR, INK, MUTED, LINE = "#FFFFFF", "#111827", "#6B7280", "#E5E7EB"
TRUTH, ODOM, ESTIMATE = "#111827", "#7C3AED", "#16A34A"
TRACK, OTHER, SCAN, PLAN = "#D6336C", "#F5A8C7", "#E03C3C", "#19A0FF"
ROUTE, MARK_OK, MARK_FAIR = "#FF8C00", "#1ACC33", "#FFBF00"

KEYS = {
    "uncertainty": [("arrow", TRUTH, "True position"), ("arrow", ODOM, "Odometry alone"),
                    ("arrow", ESTIMATE, "Estimate: odometry + ArUco"), ("tag", TRUTH, "Marker on the map"),
                    ("square", (ODOM, ESTIMATE), "Same marker, as each one sees it"),
                    ("ellipse", ESTIMATE, "95 % sure the robot is here")],
    "people": [("track", TRACK, "Person (camera and LiDAR agree)"), ("track", OTHER, "LiDAR only: not known yet"),
               ("future", TRACK, "Where they will be in 1, 2, 3 s"), ("disc", TRUTH, "Where people really are"),
               ("dots", SCAN, "Laser scan"), ("line", PLAN, "Planned path")],
    "walk": [("line", ROUTE, "Route"), ("line", PLAN, "Planned path"), ("dots", SCAN, "Laser scan"),
             ("disc", MARK_OK, "ArUco marker"), ("shade", "#8A8A8A", "Keep-out margin")],
    "mapping": [("shade", "#879B97", "Not explored yet"), ("line", INK, "Walls found"), ("dots", SCAN, "Laser scan"),
                ("disc", MARK_OK, "Marker placed well"), ("disc", MARK_FAIR, "Marker still uncertain")],
    "navigation": [("line", ROUTE, "Route"), ("line", PLAN, "Planned path"), ("dots", SCAN, "Laser scan"),
                   ("disc", MARK_OK, "ArUco marker"), ("shade", "#8A8A8A", "Keep-out margin")],
}
HUD_COLUMNS = [("error_cm", "Real error", " cm"), ("expected_cm", "Error it expects", " cm"), ("aruco", "ArUco fixes", "")]
HUD_COL_W, HUD_H = 168, 84
CAMERA_W, CAMERA_H = 352, 220            # as in make_media.sh


def font_file(weight: str) -> str:
    own = os.path.join(os.environ.get("CLIP_FONTS", ""), f"Ubuntu-{weight}.ttf")
    if os.path.isfile(own):
        return own
    return "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("" if weight == "R" else "-Bold") + ".ttf"


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_file(weight), size * S)


def rgba(colour: str, alpha: int = 255):
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5)) + (alpha,)


def tint(colour: str, share: float):
    """Colour mixed with the white of the header (the header must stay opaque)."""
    return tuple(round(255 + share * (c - 255)) for c in rgba(colour)[:3]) + (255,)


def swatch(d: ImageDraw.ImageDraw, kind: str, colour, x: int, y: int) -> int:
    """Draw one key symbol centred on height y, starting at x (final pixels); returns its width."""
    def box(x0, y0, x1, y1):
        return [S * (x + x0), S * (y + y0), S * (x + x1), S * (y + y1)]
    if kind == "arrow":
        d.line(box(0, 0, 30, 0), fill=colour, width=6 * S)
        d.polygon([(S * (x + 26), S * (y - 10)), (S * (x + 44), S * y), (S * (x + 26), S * (y + 10))], fill=colour)
        return 44
    if kind == "line":
        d.rounded_rectangle(box(0, -3, 40, 3), 3 * S, fill=colour)
        return 40
    if kind == "dots":
        for i in range(4):
            d.rectangle(box(i * 11, -4, i * 11 + 7, 3), fill=colour)
        return 40
    if kind == "future":
        for i in range(3):
            d.ellipse(box(i * 16, -5, i * 16 + 10, 5), fill=colour)
        return 42
    if kind == "disc":
        d.ellipse(box(0, -11, 22, 11), fill=colour)
        return 22
    if kind == "track":
        d.ellipse(box(0, -13, 26, 13), fill=tint(colour, 0.45), outline=colour, width=3 * S)
        d.line(box(13, 0, 34, 0), fill=colour, width=4 * S)
        d.polygon([(S * (x + 32), S * (y - 7)), (S * (x + 44), S * y), (S * (x + 32), S * (y + 7))], fill=colour)
        return 44
    if kind == "ellipse":
        d.ellipse(box(0, -11, 40, 11), fill=tint(colour, 0.35), outline=colour, width=2 * S)
        return 40
    if kind == "shade":
        d.rounded_rectangle(box(0, -11, 30, 11), 4 * S, fill=colour)
        return 30
    if kind == "square":
        for i, c in enumerate(colour):
            d.rectangle(box(i * 28, -11, i * 28 + 22, 11), fill=tint(c, 0.3), outline=c, width=3 * S)
        return 50
    if kind == "tag":
        d.rectangle(box(0, -12, 24, 12), fill=colour)
        for cx, cy in ((1, 1), (2, 1), (1, 2), (3, 2), (2, 3), (3, 3)):
            d.rectangle(box(cx * 4.8, -12 + cy * 4.8, (cx + 1) * 4.8, -12 + (cy + 1) * 4.8), fill="white")
        return 24
    raise ValueError(kind)


def build(kind: str, title: str, speed: str, panel: tuple, hud: bool, camera: bool = False) -> tuple[Image.Image, int]:
    title_f, key_f, cap_f = font("B", 34), font("M", 27), font("M", 20)
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    widths = {"arrow": 44, "line": 40, "dots": 40, "disc": 22, "track": 44, "future": 42, "ellipse": 40, "shade": 30, "square": 50, "tag": 24}
    cells = [(k, c, t, widths[k] + 12 + probe.textlength(t, font=key_f) / S) for k, c, t in KEYS[kind]]
    gap = 40
    # as few rows as fit, with the symbols of every row aligned in columns
    for per_row in range(len(cells), 0, -1):
        rows = [cells[i:i + per_row] for i in range(0, len(cells), per_row)]
        cols = [max(r[i][3] for r in rows if i < len(r)) for i in range(per_row)]
        if sum(cols) + gap * (per_row - 1) <= WIDTH - 2 * PAD:
            break
    row_h, title_h = 42, 62
    header = title_h + row_h * len(rows) + 12
    img = Image.new("RGBA", (WIDTH * S, (header + PANEL_H) * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, WIDTH * S, header * S], fill=BAR)
    d.text((PAD * S, 36 * S), title, font=title_f, fill=INK, anchor="lm")
    chip = f"{speed}x speed"
    w = probe.textlength(chip, font=cap_f) / S + 28
    d.rounded_rectangle([S * (WIDTH - PAD - w), 20 * S, S * (WIDTH - PAD), 52 * S], 16 * S, fill="#EEF2F7")
    d.text((S * (WIDTH - PAD - w / 2), 36 * S), chip, font=cap_f, fill="#374151", anchor="mm")
    for j, row in enumerate(rows):
        x, y = PAD, title_h + row_h * j + row_h // 2
        for (k, c, t, _w), col in zip(row, cols):
            used = swatch(d, k, c, round(x), y)
            d.text((S * (x + used + 12), S * y), t, font=key_f, fill=INK, anchor="lm")
            x += col + gap
    d.rectangle([0, (header - 1) * S, WIDTH * S, header * S], fill=LINE)
    split = panel[0]
    d.rectangle([S * (split - 2), header * S, S * (split + 2), (header + PANEL_H) * S], fill=BAR)
    for x0, text in ((0, "Gazebo: what really happens"), (split, "RViz: the robot's view")):
        w = probe.textlength(text, font=cap_f) / S + 28
        d.rounded_rectangle([S * (x0 + 14), S * (header + 14), S * (x0 + 14 + w), S * (header + 48)], 17 * S,
                            fill=rgba(INK, 215))
        d.text((S * (x0 + 14 + w / 2), S * (header + 31)), text, font=cap_f, fill="white", anchor="mm")
    if camera:
        x0, y0 = split + 14, header + PANEL_H - 14 - CAMERA_H
        d.rectangle([S * (x0 - 3), S * (y0 - 3), S * (x0 + CAMERA_W + 3), S * (y0 + CAMERA_H + 3)], outline=INK, width=3 * S)
        text = "Front camera"
        w = probe.textlength(text, font=cap_f) / S + 24
        d.rounded_rectangle([S * (x0 - 3), S * (y0 - 37), S * (x0 - 3 + w), S * (y0 - 5)], 8 * S, fill=rgba(INK, 235))
        d.text((S * (x0 - 3 + w / 2), S * (y0 - 21)), text, font=cap_f, fill="white", anchor="mm")
    if hud:
        x0, y0 = split + 14, header + PANEL_H - 14 - HUD_H
        d.rounded_rectangle([S * x0, S * y0, S * (x0 + HUD_COL_W * len(HUD_COLUMNS)), S * (y0 + HUD_H)], 12 * S,
                            fill=rgba(BAR, 240), outline=LINE, width=2 * S)
        for i, (_key, label, _unit) in enumerate(HUD_COLUMNS):
            d.text((S * (x0 + HUD_COL_W * (i + 0.5)), S * (y0 + 20)), label, font=font("R", 19), fill=MUTED, anchor="mm")
    return img.resize((WIDTH, header + PANEL_H), Image.LANCZOS), header


def stamp(t: float) -> str:
    t = max(t, 0.0)
    return f"{int(t // 3600)}:{int(t // 60) % 60:02d}:{t % 60:05.2f}"


def write_ass(path: str, rows: list, header: int, split: int, start: float, speed: float) -> None:
    """Numbers of the card. rows: wall-clock t + HUD_COLUMNS; start: wall clock of the first frame of the clip."""
    name = "Ubuntu" if os.path.basename(font_file("B")).startswith("Ubuntu") else "DejaVu Sans"
    out = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {WIDTH}", f"PlayResY: {header + PANEL_H}", "[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, Bold, BorderStyle, Outline, Shadow, Alignment",
           f"Style: n,{name},36,&H00271811,-1,1,0,0,5", "[Events]",
           "Format: Layer, Start, End, Style, Text"]
    y = header + PANEL_H - 14 - HUD_H + 54
    step = 0.4                                       # s of clip between changes, so the numbers can be read
    last = (float(rows[-1]["t"]) - start) / speed
    k = 0
    for n in range(math.ceil(last / step)):
        t = start + n * step * speed
        while k + 1 < len(rows) and float(rows[k + 1]["t"]) <= t:
            k += 1
        for i, (key, _label, unit) in enumerate(HUD_COLUMNS):
            x = split + 14 + HUD_COL_W * (i + 0.5)
            out.append(f"Dialogue: 0,{stamp(n * step)},{stamp((n + 1) * step)},n,"
                       f"{{\\pos({x:.0f},{y})}}{rows[k][key]}{unit}")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=sorted(KEYS))
    ap.add_argument("out")
    ap.add_argument("--title", required=True)
    ap.add_argument("--speed", default="2")
    ap.add_argument("--split", type=int, default=WIDTH // 2, help="width of the left view")
    ap.add_argument("--hud", help="CSV written by record_hud.py")
    ap.add_argument("--start", type=float, default=0.0, help="wall clock of the first frame shown (with --hud)")
    ap.add_argument("--camera", action="store_true", help="border and caption of the front camera inset")
    a = ap.parse_args()
    img, header = build(a.kind, a.title, a.speed, (a.split,), bool(a.hud), a.camera)
    img.save(a.out)
    if a.hud:
        with open(a.hud) as f:
            rows = list(csv.DictReader(f))
        write_ass(a.out + ".ass", rows, header, a.split, a.start, float(a.speed))
    print(header)


if __name__ == "__main__":
    main()
