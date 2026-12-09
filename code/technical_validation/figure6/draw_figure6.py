"""Draw Figure 6 from the supplied paired data; no reference-image pixels are used."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import reportlab
from PIL import Image, PngImagePlugin
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


W, H = 1120, 616
INK, EDGE = "#17252E", "#34454F"
LABELS = ["Day1 (NeuroScan)", "Day2 (NeuroScan)", "Day3 (Neuracle)"]
LEGEND_COLORS = ["#78A8BE", "#83AB9B", "#CBA575"]
DOTS = ["#79A7BD", "#85AE9E", "#C9A779"]
BANDS = ["#EDF3F6", "#EFF4F2", "#F8F3ED"]
META = "Paired participant-by-recording-day comprehension and held-out EEG prediction summaries."


def _font_pair():
    """Prefer the reference Arial files; otherwise use a local portable pair."""
    override = os.environ.get("PKUEEG_FONT_DIR")
    if override or os.name == "nt":
        directory = (Path(override).expanduser() if override else
                     Path(os.environ.get("WINDIR") or "C:/Windows") / "Fonts")
        paths = [directory / name for name in ("arial.ttf", "arialbd.ttf")]
        if all(p.is_file() for p in paths):
            faces = ("PKUArial", "PKUArialBold")
            for face, p in zip(faces, paths):
                pdfmetrics.registerFont(TTFont(face, str(p)))
            return faces
        if override:
            raise ValueError("PKUEEG_FONT_DIR must contain arial.ttf and arialbd.ttf; "
                             "unset it to use the portable fonts.")
    # Embedded font files in the official ReportLab wheel: no system font lookup.
    directory = Path(reportlab.__file__).parent / "fonts"
    paths = [directory / name for name in ("Vera.ttf", "VeraBd.ttf")]
    if all(p.is_file() for p in paths):
        faces = ("PKUVera", "PKUVeraBold")
        for face, p in zip(faces, paths):
            pdfmetrics.registerFont(TTFont(face, str(p)))
        return faces
    # Some Linux distributors split optional font files into their own package.
    return "Helvetica", "Helvetica-Bold"


def draw(pairs, stats, out_dir):
    """Save a vector PDF and 600-dpi PNG. accuracy is a fraction, not a percentage."""
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    dest = out_dir / "Figure6_behavior_neural.pdf"
    page_size = (450.0, 450.0 * 2063 / 3750)
    c = Canvas(str(dest), pagesize=page_size, invariant=True)
    c.setTitle("PKUEEG: Comprehension accuracy and held-out EEG prediction")
    c.setSubject(META)
    c.scale(page_size[0] / W, page_size[1] / H)
    regular_font, bold_font = _font_pair()

    def txt(x, y, s, fs, where="center", bold=False):
        c.setFillColor(HexColor(INK))
        c.setFont(bold_font if bold else regular_font, fs)
        {"left": c.drawString, "center": c.drawCentredString,
         "right": c.drawRightString}[where](x, H - y - 0.33 * fs, s)

    def line(x1, y1, x2, y2, width=1.3, color=EDGE):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.setLineCap(0)
        c.line(x1, H - y1, x2, H - y2)

    def dot(x, y, radius, color):
        c.setStrokeColor(HexColor("#27343A"))
        c.setLineWidth(1.15)
        c.setFillColor(HexColor(color))
        c.circle(x, H - y, radius, fill=1, stroke=1)

    def path(points):
        p = c.beginPath()
        for j, (x, y) in enumerate(points):
            (p.lineTo if j else p.moveTo)(x, H - y)
        return p

    for x, label, color in zip((110, 455, 799), LABELS, LEGEND_COLORS):
        line(x, 23, x + 31, 23, 3.6, color)
        txt(x + 39, 23, label, 23.5, "left")

    top, bottom = 87.0, 355.0
    daynames = ["day1", "day2", "day3"]
    rows = {s["day"]: s for s in stats}
    if set(rows) != set(daynames) or len(stats) != 3:
        raise ValueError("Expected one statistic per recording day.")
    xmin, xmax = -0.02, 0.13
    # Original plotted domain: labels at 70..100, half a percentage point of padding
    # above and below the labels in the old raster corresponds to approximately 0.9.
    ymin, ymax = 69.1, 100.9
    ypixel = lambda y: bottom - (y - ymin) / (ymax - ymin) * (bottom - top)
    for i, (left, right, day, label, color) in enumerate(zip(
            (117, 464, 810), (390, 737, 1083), daynames, LABELS, LEGEND_COLORS)):
        txt(left - 50, 63, "abc"[i], 30, "left", True)
        txt((left + right) / 2 + 1, 63, label, 24.7, bold=True)
        a = [p for p in pairs if p["day"] == day]
        x = np.array([float(p["eeg_r"]) for p in a]); y = 100 * np.array([float(p["accuracy"]) for p in a])
        if len(x) != 25 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError(f"{day}: expected 25 finite pairs.")
        if x.min() < xmin or x.max() > xmax or y.min() < ymin or y.max() > ymax:
            raise ValueError(f"{day}: observations exceed reference limits; revise axes rather than clip points.")
        if not np.isclose(np.corrcoef(x, y)[0, 1], rows[day]["r"], atol=1e-8):
            raise ValueError(f"{day}: panel-d correlation differs from panel data.")
        xp = lambda v: left + (v - xmin) / (xmax - xmin) * (right - left)
        xgrid = np.linspace(x.min(), x.max(), 200)
        slope, intercept = np.polyfit(x, y, 1)
        fit = intercept + slope * xgrid
        mse = np.sum((y - (intercept + slope * x)) ** 2) / (len(x) - 2)
        half = 2.069 * np.sqrt(mse * (1 / len(x) + (xgrid - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)))
        c.saveState()
        cp = c.beginPath(); cp.rect(left, H - bottom, right - left, bottom - top)
        c.clipPath(cp, stroke=0, fill=0)
        c.saveState()
        c.setDash([4.5, 4]); line(xp(0), top, xp(0), bottom, 1.25, "#ABB7C1")
        c.restoreState()
        polygon = path(list(zip(xp(xgrid), ypixel(fit + half))) +
                       list(zip(xp(xgrid[::-1]), ypixel((fit - half)[::-1]))))
        polygon.close()
        c.setFillColor(HexColor(BANDS[i])); c.drawPath(polygon, fill=1, stroke=0)
        line(xp(xgrid[0]), ypixel(fit[0]), xp(xgrid[-1]), ypixel(fit[-1]), 2.25, color)
        for xx, yy in zip(x, y):
            dot(xp(xx), ypixel(yy), 4.95, DOTS[i])
        c.restoreState()
        line(left, top, left, bottom); line(left, bottom, right, bottom)
        for tick in (-0.02, 0.03, 0.08, 0.13):
            xx = xp(tick); line(xx, bottom, xx, bottom + 5); txt(xx, 376, f"{tick:.2f}", 22.7)
        if i == 0:
            for tick in (70, 80, 90, 100):
                yy = ypixel(tick); line(left - 5, yy, left, yy); txt(left - 10, yy, f"{tick:.2f}", 22.4, "right")

    c.saveState(); c.translate(20, H - 222); c.rotate(90)
    c.setFont(regular_font, 24.5); c.setFillColor(HexColor(INK))
    c.drawCentredString(0, -24.5 * .33, "Comprehension accuracy (%)"); c.restoreState()
    txt(595, 407, "Held-out EEG prediction (Pearson r)", 25)
    txt(66, 450, "d", 30, "left", True)
    txt(594, 450, "Within-day behavior-neural correlations", 25.5, bold=True)
    left, right = 221, 944
    at = lambda r: left + (right - left) * float(r)
    for j, (day, yy) in enumerate(zip(daynames, (487, 514, 540.85))):
        rr, lo, hi = [float(rows[day][k]) for k in ("r", "ci_low", "ci_high")]
        if not 0 <= lo <= rr <= hi <= 1:
            raise ValueError("Interval exceeds source panel-d axis; revise scale.")
        y = 474 + (yy - 476.4) * 75 / 74.6
        color = LEGEND_COLORS[j]
        line(at(lo), y, at(hi), y, 2.4, color)
        for z in (lo, hi):
            line(at(z), y - 4.2, at(z), y + 4.2, 1.55, color)
        dot(at(rr), y, 5.7, DOTS[j])
        txt(204, y, f"Day{j+1}", 23.3, "right"); txt(960, y, f"{rr:.2f}", 23.3, "left")
    line(left, 554, right, 554)
    for j in range(6):
        xx = at(j / 5); line(xx, 554, xx, 559); txt(xx, 575, f"{j / 5:.2f}", 22.7)
    txt((left + right) / 2, 602, "Pearson r", 24.8)
    c.showPage(); c.save()

    png = dest.with_suffix(".png")
    bundled = Path(sys.executable).parents[1] / "native/poppler/Library/bin/pdftoppm.exe"
    poppler = str(bundled) if bundled.is_file() else shutil.which("pdftoppm")
    if poppler:
        subprocess.run([poppler, "-singlefile", "-png", "-scale-to-x", "3750",
                        "-scale-to-y", "2063", str(dest), str(png.with_suffix(""))], check=True)
        with Image.open(png) as src:
            rendered = src.convert("RGB")
    else:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(dest))
        try:
            page = pdf[0]
            try:
                bitmap = page.render(scale=600 / 72)
                try:
                    rendered = bitmap.to_pil().convert("RGB")
                finally:
                    bitmap.close()
            finally:
                page.close()
        finally:
            pdf.close()
    if rendered.size != (3750, 2063):
        rendered = rendered.resize((3750, 2063), Image.Resampling.LANCZOS)
    meta = PngImagePlugin.PngInfo(); meta.add_text("Description", META)
    rendered.save(png, dpi=(600, 600), pnginfo=meta)
    return dest, png
