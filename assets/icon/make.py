#!/usr/bin/env python3
"""aipro's icon: a gear with "AI" on it, and the busy frames (the gear turned, "AI" upright).
Writes assets/icon.svg, assets/icon.png (512 px, the app's icon) and assets/busy/NN.png (128 px)."""
import math, os
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.dirname(HERE)
TEETH, FRAMES, SS = 8, 8, 4          # SS: supersampling
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

def gear_points(cx, cy, r_out, r_root, teeth, phase):
    pts, step = [], 2 * math.pi / teeth
    # one tooth: root, rise, tip flat, fall, root
    for i in range(teeth):
        a = phase + i * step
        for frac, r in ((0.00, r_root), (0.06, r_root), (0.12, r_out), (0.38, r_out), (0.44, r_root)):
            t = a + frac * step
            pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    return pts

def render(size, angle_deg):
    S = size * SS
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = S / 2
    r_out, r_root = S * 0.49, S * 0.40
    phase = math.radians(angle_deg) - math.pi / 2
    outline = (18, 32, 48, 255)
    # dark outline: the same gear a little larger, behind
    d.polygon(gear_points(c, c, r_out, r_root, TEETH, phase), fill=outline)
    k = 1 - S * 0.022 / r_out
    pts = [(c + (x - c) * k, c + (y - c) * k) for x, y in gear_points(c, c, r_out, r_root, TEETH, phase)]
    d.polygon(pts, fill=(236, 160, 48, 255))
    # hub disc so the letters sit on a calm field
    hub = S * 0.345
    d.ellipse((c - hub - S*0.018, c - hub - S*0.018, c + hub + S*0.018, c + hub + S*0.018), fill=outline)
    d.ellipse((c - hub, c - hub, c + hub, c + hub), fill=(52, 58, 70, 255))
    # "AI", upright, white: sized by the letters' own height (0.42 of the icon), pixel-snapped
    fs = int(S * 0.46)
    for _ in range(3):
        f = ImageFont.truetype(FONT, fs)
        b = d.textbbox((0, 0), "AI", font=f)
        fs = int(fs * (S * 0.42) / (b[3] - b[1]))
    f = ImageFont.truetype(FONT, fs)
    b = d.textbbox((0, 0), "AI", font=f)
    d.text((c - (b[2] - b[0]) / 2 - b[0], c - (b[3] - b[1]) / 2 - b[1]), "AI", font=f, fill=(255, 255, 255, 255))
    return im.resize((size, size), Image.LANCZOS)

def svg():
    S = 512
    c = S / 2
    pts = gear_points(c, c, S * 0.49, S * 0.385, TEETH, -math.pi / 2)
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    k = 1 - S * 0.022 / (S * 0.49)
    inner = " ".join(f"{c + (x - c) * k:.1f},{c + (y - c) * k:.1f}" for x, y in pts)
    hub = S * 0.345
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{S}" height="{S}">
  <polygon points="{poly}" fill="#122030"/>
  <polygon points="{inner}" fill="#eca030"/>
  <circle cx="{c}" cy="{c}" r="{hub + S*0.018:.1f}" fill="#122030"/>
  <circle cx="{c}" cy="{c}" r="{hub:.1f}" fill="#343a46"/>
  <text x="{c}" y="{c}" font-family="DejaVu Sans" font-weight="bold" font-size="{S*0.46:.0f}" fill="#fff"
        stroke="#122030" stroke-width="{S*0.036:.1f}" paint-order="stroke" text-anchor="middle" dominant-baseline="central">AI</text>
</svg>
'''

os.makedirs(os.path.join(ASSETS, "busy"), exist_ok=True)
open(os.path.join(ASSETS, "icon.svg"), "w").write(svg())
render(512, 0).save(os.path.join(ASSETS, "icon.png"))
pitch = 360 / TEETH
for i in range(FRAMES):
    render(128, i * pitch / FRAMES).save(os.path.join(ASSETS, "busy", f"{i:02d}.png"))
for old in range(FRAMES, 16):
    p = os.path.join(ASSETS, "busy", f"{old:02d}.png")
    if os.path.exists(p):
        os.remove(p)
# contact sheet: static + frames at tray sizes on light and dark panels
sizes = [16, 22, 24, 32, 48]
sheet = Image.new("RGBA", (sum(s + 8 for s in sizes) + 8, 2 * (48 + 8) + 8), (0, 0, 0, 0))
for row, bg in enumerate([(235, 235, 235, 255), (40, 40, 44, 255)]):
    x = 8
    for s in sizes:
        panel = Image.new("RGBA", (s + 4, 48 + 4), bg)
        ic = render(s, 0)
        panel.paste(ic, (2, (52 - s) // 2), ic)
        sheet.paste(panel, (x, 8 + row * 56))
        x += s + 8
sheet.save(os.path.join(HERE, "sheet.png"))
