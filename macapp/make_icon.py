"""Renders the FID Lab app icon (two Gaussian clouds + the Frechet distance between them) to an .iconset."""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

S = 2048                      # supersampled canvas; downsampled for each icon size
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
k = S / 1024                  # Apple icon grid: 824px rounded square inside 1024 canvas
x0, y0, x1, y1 = (100 * k, 100 * k, 924 * k, 924 * k)
radius = 185 * k

mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([x0, y0, x1, y1], radius, fill=255)

# Background: vertical navy gradient
grad = np.linspace(0, 1, S)[:, None]
top, bottom = np.array([38, 44, 72]), np.array([13, 15, 26])
bg = \
    np.broadcast_to((top * (1 - grad) + bottom * grad)[:, None, :], (S, S, 3))
art = Image.fromarray(bg.astype(np.uint8)).convert("RGBA")

# Faint grid
grid = Image.new("RGBA", (S, S), (0, 0, 0, 0))
g = ImageDraw.Draw(grid)
for i in range(1, 6):
    p = x0 + (x1 - x0) * i / 6
    g.line([(p, y0), (p, y1)], fill=(255, 255, 255, 12), width=int(2 * k))
    q = y0 + (y1 - y0) * i / 6
    g.line([(x0, q), (x1, q)], fill=(255, 255, 255, 12), width=int(2 * k))
art.alpha_composite(grid)

rng = np.random.default_rng(7)
clouds = [  # centre, covariance axes, rotation, colour
    ((410, 590), (150, 95), 35, (170, 178, 192)),   # real
    ((620, 430), (140, 90), 35, (109, 141, 255)),   # generated
]
for (cx, cy), (a, b), rot, col in clouds:
    th = math.radians(rot)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    pts = (rng.standard_normal((340, 2)) * [a * 0.55, b * 0.55]) @ R.T + [cx, cy]
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for x, y in pts:
        r = 9 * k
        gd.ellipse([x * k - r, y * k - r, x * k + r, y * k + r], fill=col + (235,))
    art.alpha_composite(glow)
    # 2-sigma covariance ellipse
    ell = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(ell).ellipse([(cx - a) * k, (cy - b) * k, (cx + a) * k, (cy + b) * k], outline=col + (255,), width=int(9 * k))
    ell = ell.rotate(-rot, center=(cx * k, cy * k), resample=Image.BICUBIC)
    art.alpha_composite(ell)

# The Frechet distance: orange segment between the two means
(ax, ay), (bx, by) = clouds[0][0], clouds[1][0]
d = ImageDraw.Draw(art)
orange = (245, 147, 74, 255)
d.line([(ax * k, ay * k), (bx * k, by * k)], fill=orange, width=int(20 * k))
for x, y in ((ax, ay), (bx, by)):
    r = 30 * k
    d.ellipse([x * k - r, y * k - r, x * k + r, y * k + r], fill=orange, outline=(255, 255, 255, 255), width=int(8 * k))

# Clip to the rounded square, add subtle inner highlight and a drop shadow
art.putalpha(ImageChops.multiply(art.getchannel("A"), mask))
hl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ImageDraw.Draw(hl).rounded_rectangle([x0, y0, x1, y1], radius, outline=(255, 255, 255, 40), width=int(4 * k))
art.alpha_composite(hl)
shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ImageDraw.Draw(shadow).rounded_rectangle([x0, y0 + 12 * k, x1, y1 + 12 * k], radius, fill=(0, 0, 0, 110))
shadow = shadow.filter(ImageFilter.GaussianBlur(18 * k))
icon = Image.alpha_composite(shadow, art)

for size in (16, 32, 64, 128, 256, 512, 1024):
    im = icon.resize((size, size), Image.LANCZOS)
    if size <= 512:
        im.save(out / f"icon_{size}x{size}.png")
    if size >= 32:
        im.save(out / f"icon_{size // 2}x{size // 2}@2x.png")
icon.resize((1024, 1024), Image.LANCZOS).save(out.parent / "icon_preview.png")
print("ok")
