"""The Sun turning: H-alpha | calcium | predicted field, day after day, from the month images of pack.py

    python beyond_afm/solar_history/show/movie.py SITE FIRST LAST OUT.mp4     days as YYYYMMDD; four days a second, missing days hold the last picture and say so"""
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.font_manager as fm
import numpy as np
from PIL import Image, ImageDraw, ImageFont

site, first, last, out = sys.argv[1:]
C, W, H, GO = 300, 1280, 560, 380
font = lambda s: ImageFont.truetype(fm.findfont("DejaVu Sans"), s)  # noqa: E731
rows, n = {}, {}
for r in json.loads(Path(site, "days.json").read_text()):
    m = r["day"][:6]
    rows[r["day"]] = n[m] = n.get(m, -1) + 1
mask = Image.new("L", (GO * 2, GO * 2))
ImageDraw.Draw(mask).ellipse((2, 2, GO * 2 - 3, GO * 2 - 3), fill=255)
mask, month, frame = mask.resize((GO, GO), Image.LANCZOS), {}, None
p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "4", "-i", "-", "-r", "24", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
d, end = (dt.datetime.strptime(q, "%Y%m%d") for q in (first, last))
while d <= end:
    k = d.strftime("%Y%m%d")
    f = Image.new("RGB", (W, H), "#1a0b2b")
    if k in rows:
        if k[:6] not in month:
            month = {k[:6]: Image.open(Path(site, "m", k[:6] + ".webp")).convert("RGB")}
        frame = [month[k[:6]].crop((j * C, rows[k] * C, j * C + C, rows[k] * C + C)).resize((GO, GO), Image.LANCZOS) for j in range(3)]
    q = ImageDraw.Draw(f)
    for j, s in enumerate(("H-alpha print", "Calcium print", "Predicted magnetic field")):
        x = 35 + j * (GO + 35)
        if frame:
            f.paste(frame[j], (x, 80), mask)
        q.text((x + GO / 2, 485), s, "#f7f0f4", font(22), anchor="mm")
    q.text((W / 2, 40), f"{d.day} {d:%B %Y}" + ("" if k in rows else "  (no picture, last one held)"), "#f7f0f4", font(30), anchor="mm")
    q.text((35 + 2.5 * GO + 70, 517), "red plus, blue minus", "#c9b8d3", font(18), anchor="mm")
    p.stdin.write(np.asarray(f).tobytes())
    d += dt.timedelta(1)
p.stdin.close()
sys.exit(p.wait())
