"""A Christmas hat on Holly's still, for `--christmas` (face/server.py).

Ditto animates the still: whatever sits on his head moves with it, as long as it's inside the box
Ditto crops round his face (2.3 times the face, its edges feathered), so the hat stays close to
his head, its tip hanging beside it.

Two hats. One cut from a photo (cut(): GrabCut, seeded by its red and white), kept with its
brim's corners in face/data/hat.png and hat.json, and placed on him (place()): flipped, scaled
and turned so the brim sits low on his forehead, cocked, his still made smaller to fit it. Without
one, a drawn hat (make()): velvet in a tube bending over, a fur band and pompom of thousands of
strands, each shaded as lit from above and in front, as he is.

    face\\.venv\\Scripts\\python face\\make_hat.py [--cut PHOTO [--box ..] [--brim ..]] [--drawn]

writes face/data/holly_colour_christmas.jpg; face/server.py makes it itself when it's missing or
older than his still or the cut hat. The placements fit his still: 1820x1024, his crown at about
(885, 105).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FACE = Path(__file__).parent
LIGHT = np.array([-0.25, -0.55, 0.8])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
VELVET = np.array([0.60, 0.035, 0.05])
FUR = np.array([0.96, 0.93, 0.87])  # a warm white, as his film is warm
BAND_Y = 262  # the band's ends, across his head at the hairline
JAUNT = 10.0  # degrees the whole hat is tipped over, down to the right where its tip hangs
PIVOT = np.array([885.0, 285.0])  # tipped about the middle of the band


def tipped(points):
    a = np.radians(JAUNT)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])  # clockwise, y down
    return (np.asarray(points, float) - PIVOT) @ rot.T + PIVOT


def bezier(p, n):
    t = np.linspace(0, 1, n)[:, None]
    p = [np.array(q, float) for q in p]
    return ((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2]
            + t ** 3 * p[3]), t[:, 0]


def tube(size, centres, radii):
    """For each pixel of `size` (w, h): how far across the nearest cross-section of a tube along
    `centres` (u, 0 on its axis, 1 at its edge; inf outside), the offset to it (dx, dy) and
    where along it (0 to 1)."""
    w, h = size
    u = np.full((h, w), np.inf)
    off = np.zeros((h, w, 2))
    along = np.zeros((h, w))
    for i, ((cx, cy), r) in enumerate(zip(centres, radii)):
        x0, x1 = int(max(cx - r - 1, 0)), int(min(cx + r + 2, w))
        y0, y1 = int(max(cy - r - 1, 0)), int(min(cy + r + 2, h))
        if x0 >= x1 or y0 >= y1:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        dx, dy = xs - cx, ys - cy
        q = np.sqrt(dx * dx + dy * dy) / r
        better = q < u[y0:y1, x0:x1]
        u[y0:y1, x0:x1][better] = q[better]
        off[y0:y1, x0:x1][better] = np.stack([dx, dy], -1)[better] / r
        along[y0:y1, x0:x1][better] = i / max(len(centres) - 1, 1)
    return u, off, along


def lit(u, off):
    """Light on a round surface: u across it, off the direction out from its axis."""
    nz = np.sqrt(np.clip(1 - np.minimum(u, 1) ** 2, 0, 1))
    n = np.concatenate([off, nz[..., None]], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    return np.clip(n @ LIGHT, 0, 1), nz


def grain(shape, sigma, seed):
    rng = np.random.default_rng(seed)
    g = Image.fromarray((rng.random(shape[:2]) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    g = np.asarray(g, float) / 255
    return (g - g.mean()) / (g.std() + 1e-9)


def fur(layer: Image.Image, centres, radii, normals, count, colour_at, length, seed, rng_scale=1.0):
    """Strands over a tube (or ball): from points across it, out along its surface."""
    rng = np.random.default_rng(seed)
    draw = ImageDraw.Draw(layer, "RGBA")
    k = rng.integers(0, len(centres), count)
    v = rng.uniform(0, 1, count) ** 0.7 * np.sign(rng.uniform(-1, 1, count))
    for i, s in zip(k, v):
        c, r, nrm = centres[i], radii[i], normals[i]
        p = c + nrm * s * r * 0.95
        out = nrm * np.sign(s) * abs(s) + rng.normal(0, 0.55, 2) * rng_scale
        out /= np.linalg.norm(out) + 1e-9
        ln = length * rng.uniform(0.5, 1.2) * (0.45 if out[1] > 0.3 else 1.0)  # hanging fur lies flatter
        q = p + out * ln
        col = colour_at(p) * rng.uniform(0.82, 1.08)
        a = int(rng.uniform(80, 170))
        draw.line([tuple(p), tuple(q)], fill=tuple(int(x) for x in np.clip(col * 255, 0, 255)) + (a,),
                  width=int(rng.integers(1, 3)))


def make(image: Path, out: Path, scale: int = 2):
    still = Image.open(image).convert("RGB")
    W, H = still.size
    S = scale
    w, h = W * S, H * S
    base = np.asarray(still, float) / 255

    # The cone: up from behind the band, over to the right, its tip drooping beside his head.
    cone, t = bezier([(880, BAND_Y - 5), (895, 70), (1150, 40), (1300, BAND_Y + 85)], 500)
    rc = 232 * (1 - t) ** 1.45 + 26 * t
    # The band round his head: a little lower in the middle, cocked down to the right.
    bx = np.linspace(612, 1158, 300)
    band = np.stack([bx, BAND_Y + 26 * (1 - ((bx - 885) / 273) ** 2) + 0.05 * (bx - 885)], -1)
    rb = np.full(len(band), 56.0)
    rb *= np.sqrt(np.clip(1 - ((bx - 885) / 285) ** 8, 0.05, 1))  # rounded ends
    lump = np.random.default_rng(7).normal(0, 1, 40)
    rb *= 1 + 0.07 * np.interp(np.linspace(0, 39, len(bx)), np.arange(40), lump)  # plush, not a pipe
    tip = cone[-1] + np.array([4, 30])
    cone, band, tip = tipped(cone), tipped(band), tipped(tip)  # at a jaunty angle
    rp = 66.0

    # Velvet, shaded, its nap a fine grain and a few soft folds.
    u, off, along = tube((w, h), cone * S, rc * S)
    d, nz = lit(u, off)
    folds = 1 + 0.10 * np.sin(along * 38 + off[..., 0] * 3) * np.clip(along * 2, 0, 1)
    nap = 1 + 0.05 * grain((h, w), 2.0 * S, 1)
    rim = (1 - nz) ** 3
    vel = VELVET * (0.22 + 0.95 * d[..., None]) * folds[..., None] * nap[..., None]
    vel += np.array([0.35, 0.08, 0.10]) * rim[..., None] * 0.35  # velvet's sheen at the edges
    vel_a = np.clip((1 - u) * 60 * S / 4, 0, 1)  # a pixel or so of soft edge
    ys, xs = np.mgrid[0:h, 0:w]
    under = (ys > np.interp(xs / S, band[:, 0], band[:, 1]) * S) & (xs < band[-1, 0] * S - 40 * S)
    vel_a *= ~under  # none below the band (it's inside it), but the tip hangs past it

    # Fur: a shaded base, slightly inside the band, then strands.
    ub, offb, _ = tube((w, h), band * S, rb * S * 0.9)
    db, nzb = lit(ub, offb)
    clumps = 1 + 0.10 * grain((h, w), 5.0 * S, 2) + 0.04 * grain((h, w), 1.0 * S, 6)
    fur_base = FUR * (0.42 + 0.62 * db[..., None]) * clumps[..., None]
    fur_a = np.clip((1 - ub) * 30 * S / 4, 0, 1)
    up, offp, _ = tube((w, h), [tip * S], [rp * S * 0.8])
    dp, _ = lit(up, offp)
    pom_base = FUR * (0.40 + 0.65 * dp[..., None])
    pom_a = np.clip((1 - up) * 30 * S / 4, 0, 1)

    # His head under the band, in its shadow.
    shadow = Image.fromarray((np.clip(1 - ub / 1.1, 0, 1) * 255).astype(np.uint8)).resize((W, H))
    shadow = np.asarray(shadow.transform((W, H), Image.AFFINE, (1, 0, 0, 0, 1, -14))
                        .filter(ImageFilter.GaussianBlur(16)), float) / 255
    pic = base * (1 - 0.55 * shadow[..., None])
    pic = np.asarray(Image.fromarray((pic * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS), float) / 255

    pic = pic * (1 - vel_a[..., None]) + vel * vel_a[..., None]
    # The cone's shadow under the band's top edge, on the velvet.
    pic = pic * (1 - fur_a[..., None]) + fur_base * fur_a[..., None]
    pic = pic * (1 - pom_a[..., None]) + pom_base * pom_a[..., None]

    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    tang = np.gradient(band, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    nb = np.stack([tang[:, 1], -tang[:, 0]], -1)  # across the band, upwards
    shade = lambda p: FUR * (0.5 + 0.55 * np.clip(1 - (p[1] / S - BAND_Y + 45) / 140, 0, 1))
    fur(layer, band * S, rb * S, nb, 45000, shade, 20 * S, 3)
    ang = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    ring = np.stack([np.cos(ang), np.sin(ang)], -1)
    fur(layer, [tip * S] * 360, [rp * S * 0.75] * 360, ring, 9000,
        lambda p: FUR * (0.5 + 0.55 * np.clip(1 - (p[1] / S - tip[1] + rp) / (2 * rp), 0, 1)), 18 * S, 4)
    fl = np.asarray(layer, float) / 255
    pic = pic * (1 - fl[..., 3:]) + fl[..., :3] * fl[..., 3:]

    # Film grain over what's new, as on the rest of him.
    new = np.clip(vel_a + fur_a + pom_a + fl[..., 3], 0, 1)
    pic += (grain((h, w), 0.8, 5) * 0.012 * new)[..., None]
    img = Image.fromarray((np.clip(pic, 0, 1) * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)
    img.save(out, quality=95)
    return out


# -- a hat from a photo ---------------------------------------------------------------------------

HAT = FACE / "data" / "hat.png"  # a hat cut from a photo (cut()), its brim's corners beside it


def cut(photo: Path, box: tuple[int, int, int, int], brim: tuple[float, float, float, float],
        out: Path = HAT) -> Path:
    """The hat in `photo`, cut out: inside `box` (x0, y0, x1, y1), its red velvet and white fur
    seed OpenCV's GrabCut, which finds the rest of it and leaves the hair and the room. Saved as
    RGBA, trimmed, with `brim` (the brim's lower left and right corners, in the photo) beside it
    in a .json. OpenCV is in the face's environment."""
    import json

    import cv2

    src = np.asarray(Image.open(photo).convert("RGB"))
    h, w = src.shape[:2]
    r, g, b = [src[..., i].astype(int) for i in range(3)]
    x0, y0, x1, y1 = box
    inside = np.zeros((h, w), bool)
    inside[y0:y1, x0:x1] = True
    red = (r > 110) & (r > 2.0 * g) & (r > 1.8 * b)
    white = (np.minimum(np.minimum(r, g), b) > 175) & (src.max(-1).astype(int) - src.min(-1) < 45)
    mask = np.where(inside, cv2.GC_PR_BGD, cv2.GC_BGD).astype(np.uint8)
    mask[inside & (red | white)] = cv2.GC_PR_FGD
    mask[inside & red & (r > 150)] = cv2.GC_FGD
    cv2.grabCut(src[..., ::-1].copy(), mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 8,
                cv2.GC_INIT_WITH_MASK)
    m = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    # Hair and room seen through the gap where the hat folds over its brim, which GrabCut keeps:
    # brown, its blue well under its green. The velvet has next to no green; the fur, even in
    # the red's light, as much blue as green.
    gr = g / np.maximum(r, 1)
    brown = (gr > 0.4) & (gr < 0.85) & (b < 0.8 * g) & (src.max(-1) < 215)
    m[brown] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    m = lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])  # the hat, not a stray bright patch
    ys, xs = np.nonzero(m)
    t = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    rgba = np.dstack([src, m.astype(np.uint8) * 255])[t[1]:t[3], t[0]:t[2]]
    Image.fromarray(rgba).save(out)
    lx, ly, rx, ry = brim
    out.with_suffix(".json").write_text(json.dumps({"brim": [lx - t[0], ly - t[1], rx - t[0], ry - t[1]]}))
    return out


# Where the brim's lower corners go on his still (1820x1024, as it is): pulled down over the top of
# his forehead, its ends over his temples, cocked down to the right where the tip hangs.
BRIM_ON_HIM = ((614.0, 354.0), (1132.0, 426.0))
SHRINK = 0.85  # his still made smaller, kept at the bottom: his crown is ~100 px from the top, and
               # a hat worn as in the photo is as tall again
FLIP = True  # the photo's hat hangs to the left; his light is from the right, so it hangs right


def place(image: Path, out: Path, hat: Path = HAT, brim_on_him=BRIM_ON_HIM, shrink: float = SHRINK,
          flip: bool = FLIP) -> Path:
    """The hat from cut() on his still: scaled, turned and moved so its brim's lower corners
    land on `brim_on_him`; his still made `shrink` as big, at the bottom, for room above. A soft shadow under
    the brim on his head; the cut's edge eased off by a pixel, so none of the photo's room
    comes with it."""
    import json

    still = Image.open(image).convert("RGB")
    W, H = still.size
    edge = np.concatenate([np.asarray(still)[[0, -1]].reshape(-1, 3), np.asarray(still)[:, [0, -1]].reshape(-1, 3)])
    moved = Image.new("RGB", (W, H), tuple(int(v) for v in np.median(edge, 0)))  # his black isn't quite
    small = still.resize((round(W * shrink), round(H * shrink)), Image.LANCZOS)
    dx, dy = (W - small.size[0]) // 2, H - small.size[1]
    moved.paste(small, (dx, dy))
    on_him = lambda x, y: complex(dx + x * shrink, dy + y * shrink)  # the still's point, now
    rgba = Image.open(hat).convert("RGBA")
    lx, ly, rx, ry = json.loads(hat.with_suffix(".json").read_text())["brim"]
    if flip:
        rgba = rgba.transpose(Image.FLIP_LEFT_RIGHT)
        w = rgba.size[0]
        lx, ly, rx, ry = w - rx, ry, w - lx, ly  # still left, then right
    alpha = rgba.getchannel("A").filter(ImageFilter.MinFilter(3))  # a pixel in from the edge
    rgb = np.asarray(rgba.convert("RGB"), float) * (np.asarray(alpha, float)[..., None] / 255)
    pre = np.dstack([rgb, np.asarray(alpha, float)])  # premultiplied: no dark fringe when scaled

    # The similarity taking the brim's corners in the photo to his: z -> a z + c, as complex numbers.
    p0, p1 = complex(lx, ly), complex(rx, ry)
    (h0x, h0y), (h1x, h1y) = brim_on_him
    q0, q1 = on_him(h0x, h0y), on_him(h1x, h1y)
    a = (q1 - q0) / (p1 - p0)
    c = q0 - a * p0
    inv_a, inv_c = 1 / a, -c / a  # his pixel -> the photo's, as PIL's transform wants
    data = (inv_a.real, -inv_a.imag, inv_c.real, inv_a.imag, inv_a.real, inv_c.imag)
    layers = [Image.fromarray(pre[..., i].astype(np.float32), "F").transform((W, H), Image.AFFINE, data,
                                                                            Image.BICUBIC)
              for i in range(4)]
    warped = np.stack([np.asarray(L, float) for L in layers], -1)
    A = np.clip(np.asarray(Image.fromarray(np.clip(warped[..., 3], 0, 255).astype(np.uint8))
                           .filter(ImageFilter.GaussianBlur(0.8)), float) / 255, 0, 1)
    col = np.clip(warped[..., :3] / np.maximum(warped[..., 3:], 1e-3), 0, 1)  # premultiplied by alpha/255

    base = np.asarray(moved, float) / 255
    sh = Image.fromarray((A * 255).astype(np.uint8)).transform((W, H), Image.AFFINE, (1, 0, 0, 0, 1, -16))
    sh = np.asarray(sh.filter(ImageFilter.GaussianBlur(18)), float) / 255
    base *= 1 - 0.5 * sh[..., None] * (1 - A[..., None])
    pic = base * (1 - A[..., None]) + col * A[..., None]
    Image.fromarray((np.clip(pic, 0, 1) * 255).astype(np.uint8)).save(out, quality=95)
    return out


def christmas(image: Path, out: Path) -> Path:
    """His still with a hat: the one cut from a photo if there is one (face/data/hat.png), or
    the drawn one."""
    return place(image, out) if HAT.exists() and HAT.with_suffix(".json").exists() else make(image, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Put a Christmas hat on Holly's still")
    p.add_argument("--image", default=str(FACE / "data" / "holly_colour.jpg"))
    p.add_argument("--out", default=str(FACE / "data" / "holly_colour_christmas.jpg"))
    p.add_argument("--cut", metavar="PHOTO", help="first cut the hat out of this photo (face/data/hat.png)")
    p.add_argument("--box", default="80,90,430,430", help="with --cut: x0,y0,x1,y1 round the hat")
    p.add_argument("--brim", default="205,322,408,250",
                   help="with --cut: the brim's lower left and right corners, x,y,x,y")
    p.add_argument("--drawn", action="store_true", help="the drawn hat, even with a cut one")
    a = p.parse_args()
    if a.cut:
        print(cut(Path(a.cut), tuple(map(int, a.box.split(","))), tuple(map(float, a.brim.split(",")))))
    print(make(Path(a.image), Path(a.out)) if a.drawn else christmas(Path(a.image), Path(a.out)))
