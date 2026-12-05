# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow"]
# ///
"""Labelled comparison sheet: images in a grid, each with a caption bar.

    uv run tools/sheet.py out.png --cols 2 "a.png=Original Lucerna 64 spp" "b.png=Cycles 256 spp" ...
    uv run tools/sheet.py out.png --crop 0.55,0.45,0.95,0.95 ...   # same crop of every image (fractions)
"""
import argparse

from PIL import Image, ImageDraw, ImageFont


def font(size):
    for name in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("items", nargs="+", help="path=caption")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--width", type=int, default=960, help="cell width in px")
    ap.add_argument("--crop", help="x0,y0,x1,y1 fractions applied to every image")
    a = ap.parse_args()

    cells = []
    for it in a.items:
        path, _, cap = it.partition("=")
        im = Image.open(path).convert("RGB")
        if a.crop:
            x0, y0, x1, y1 = map(float, a.crop.split(","))
            W, H = im.size
            im = im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))
        h = round(im.height * a.width / im.width)
        resample = Image.LANCZOS if im.width > a.width else Image.NEAREST
        cells.append((im.resize((a.width, h), resample), cap or path))

    bar = 34
    ch = max(c[0].height for c in cells) + bar
    rows = (len(cells) + a.cols - 1) // a.cols
    sheet = Image.new("RGB", (a.cols * a.width + (a.cols - 1) * 6, rows * ch + (rows - 1) * 6), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    f = font(20)
    for i, (im, cap) in enumerate(cells):
        x = (i % a.cols) * (a.width + 6)
        y = (i // a.cols) * (ch + 6)
        sheet.paste(im, (x, y + bar))
        d.text((x + 10, y + 6), cap, fill=(235, 235, 235), font=f)
    sheet.save(a.out, optimize=True)
    print(a.out, sheet.size)


if __name__ == "__main__":
    main()
