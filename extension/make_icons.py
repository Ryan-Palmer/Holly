"""The extension's icons, made locally: Holly's face from face/data/holly_colour.jpg, cropped
square, at Chrome's sizes, into extension/icons/. Neither the picture nor the icons go into git
(face/data/ and extension/icons/ are ignored): his likeness stays on this PC. Without the
picture, a plain yellow "H" on black, so the extension still loads.

    python extension/make_icons.py
"""

from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
FACE = HERE.parent / "face" / "data" / "holly_colour.jpg"
OUT = HERE / "icons"
SIZES = (16, 32, 48, 128)
CROP = (483, 85, 1283, 885)  # the face, square, in the 1820x1024 picture


def source() -> Image.Image:
    if FACE.exists():
        return Image.open(FACE).convert("RGB").crop(CROP)
    im = Image.new("RGB", (256, 256), "black")
    d = ImageDraw.Draw(im)
    d.ellipse((16, 16, 240, 240), fill="#ffe600")
    d.rectangle((84, 64, 108, 192), fill="black")
    d.rectangle((148, 64, 172, 192), fill="black")
    d.rectangle((84, 116, 172, 140), fill="black")
    return im


def main() -> None:
    OUT.mkdir(exist_ok=True)
    im = source()
    for size in SIZES:
        im.resize((size, size), Image.LANCZOS).save(OUT / f"holly{size}.png")
    print(f"icons written to {OUT} ({'his face' if FACE.exists() else 'a plain H'})")


if __name__ == "__main__":
    main()
