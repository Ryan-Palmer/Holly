"""Screenshots for the evals' made-up pages (app/canned_pages.py): drawn, not captured, so the
step model sees a page laid out as YouTube lays one out, each thing it can pick numbered on a
yellow label at its top left, as the extension marks a real one. Without them the made-up pages
were text alone, harder than live, where every step has a screenshot.

Each element is placed by its "zone": the header, the side menu, the row of topics, the grid of
video cards, an advert, the player and its controls, the row under it, the column of videos up
next. What's "further down" isn't on screen."""

from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG, CARD, PLAYER, TEXT, DIM, YELLOW = (15, 15, 15), (48, 48, 48), (25, 40, 60), (241, 241, 241), (170, 170, 170), \
    (255, 214, 0)
Box = tuple[int, int, int, int]


def _font(size: int, bold: bool = False):
    for name in (("arialbd.ttf" if bold else "arial.ttf"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit(d: ImageDraw.ImageDraw, text: str, font, width: int) -> str:
    """The text, cut to fit the width, with an ellipsis if it was cut."""
    if d.textlength(text, font=font) <= width:
        return text
    while text and d.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text.rstrip() + "…"


def _wrap(d: ImageDraw.ImageDraw, text: str, font, width: int, lines: int = 2) -> list[str]:
    out, line = [], ""
    for word in text.split():
        if d.textlength(f"{line} {word}".strip(), font=font) <= width:
            line = f"{line} {word}".strip()
        else:
            out.append(line)
            line = word
            if len(out) == lines:
                return out[:-1] + [_fit(d, out[-1] + " " + word, font, width)]
    if line:
        out.append(line)
    return out[:lines]


MAST = {"Guide": (16, 14, 46, 46), "YouTube Home": (56, 14, 176, 46), "Search box": (420, 12, 900, 48),
        "Search": (900, 12, 960, 48), "Search with your voice": (972, 12, 1012, 48), "Create": (1080, 14, 1150, 46),
        "Notifications": (1160, 14, 1200, 46), "Account menu": (1222, 14, 1262, 46)}
CONTROLS_LEFT = ["Pause (k)", "Next (SHIFT+n)", "Mute (m)", "Volume"]
# The player's buttons are icons, drawn as these.
ICONS = {"Pause (k)": "II", "Play (k)": "►", "Next (SHIFT+n)": "►|", "Mute (m)": "◄)",
         "Subtitles/closed captions (c)": "CC", "Settings": "☼", "Miniplayer (i)": "□", "Theatre mode (t)": "▬",
         "Full screen (f)": "[ ]"}
CONTROLS_RIGHT = ["Subtitles/closed captions (c)", "Settings", "Miniplayer (i)", "Theatre mode (t)", "Full screen (f)"]


def scrolled_layout(elements: list[dict]) -> dict[int, Box]:
    """Scrolled down a screenful: the header stays, and what was further down fills the screen,
    a row each, in two columns (the comments and Shorts on the left, more videos on the right)."""
    boxes: dict[int, Box] = {}
    rows = {"left": 72, "right": 72}
    for i, e in enumerate(elements):
        if e.get("zone") == "mast":
            boxes[i] = MAST["Search box" if e["kind"] == "search box" else e["name"]]
        elif e.get("below"):
            side = "right" if e.get("zone") in ("next", "tile") else "left"
            x0, y = (24, rows["left"]) if side == "left" else (660, rows["right"])
            wide = 30 if e["name"].startswith("Go to channel") else 600 if e["kind"] == "text box" else 560
            if y + 30 <= H:
                boxes[i] = (x0, y, x0 + wide, y + 30)
            rows[side] += 40
    return boxes


def layout(elements: list[dict], scrolled: bool = False) -> dict[int, Box]:
    """Where each element on screen is drawn: its index -> (x0, y0, x1, y1)."""
    if scrolled:
        return scrolled_layout(elements)
    boxes: dict[int, Box] = {}
    side_y, chip_x, slot, next_y, under_x = 72, 220, 0, 64, 24
    card = None  # the card being placed: the top left of its picture
    for i, e in enumerate(elements):
        zone, name = e.get("zone", ""), e["name"]
        if e.get("below"):
            continue
        if zone == "mast":
            boxes[i] = MAST["Search box" if e["kind"] == "search box" else name]
        elif zone == "side":
            boxes[i] = (12, side_y, 196, side_y + 30)
            side_y += 50 if name == "Liked videos" else 34  # a gap before the subscriptions
        elif zone == "chips":
            w = 34 + len(name) * 8
            if chip_x + w < W - 12:
                boxes[i] = (chip_x, 66, chip_x + w, 98)
            chip_x += w + 10
        elif zone in ("tile", "ad"):
            if "Now playing" in name or (zone == "ad" and e["kind"] == "link"):
                x0, y0 = 220 + (slot % 3) * 352, 112 + (slot // 3) * 290
                slot += 1
                card = (x0, y0)
                if y0 + 196 <= H:
                    boxes[i] = (x0, y0, x0 + 336, y0 + 189)
                continue
            if card is None:
                continue
            x0, y0 = card
            spot = {"title": (x0 + 48, y0 + 198, x0 + 310, y0 + 238), "menu": (x0 + 312, y0 + 198, x0 + 336, y0 + 222),
                    "avatar": (x0, y0 + 198, x0 + 38, y0 + 236), "channel": (x0 + 48, y0 + 242, x0 + 260, y0 + 262)}
            key = ("menu" if name in ("Action menu", "My Ad Centre") else "avatar" if name.startswith("Go to channel")
                   else "title" if "watch" in (e.get("href") or "") else "channel")
            if spot[key][3] <= H:
                boxes[i] = spot[key]
        elif zone == "player":
            if name in CONTROLS_LEFT or name == "Play (k)":
                k = 0 if name == "Play (k)" else CONTROLS_LEFT.index(name)
                boxes[i] = (40 + k * 66, 510, 40 + k * 66 + (120 if name == "Volume" else 58), 548)
            elif name in CONTROLS_RIGHT:
                k = CONTROLS_RIGHT.index(name)
                boxes[i] = (540 + k * 66, 510, 598 + k * 66, 548)
            elif name == "Seek slider":
                boxes[i] = (40, 490, 864, 504)
        elif zone == "under":
            if name == "...more":
                boxes[i] = (24, 690, 120, 712)
                continue
            w = 150 if e["kind"] == "link" else 76
            if under_x + w <= 880:
                boxes[i] = (under_x, 616, under_x + w, 650)
            under_x += w + 4
        elif zone == "next":
            if "Now playing" in name:
                card = (900, next_y)
                if next_y + 90 <= H:
                    boxes[i] = (900, next_y, 1060, next_y + 90)
                next_y += 104
                continue
            if card is None:
                continue
            x0, y0 = card
            if "watch" in (e.get("href") or ""):
                boxes[i] = (1068, y0, 1262, y0 + 40)
            elif not name.startswith("Go to channel") and name != "Action menu":
                boxes[i] = (1068, y0 + 46, 1262, y0 + 66)
    return boxes


def draw(page: dict, pairs: list[list], scrolled: bool = False) -> bytes:
    """The page as a JPEG, each of `pairs` ([its index, the number given]) labelled; scrolled
    down a screenful, what was further down."""
    els = page["elements"]
    boxes = layout(els, scrolled)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    small, body, bold, big = _font(13), _font(15), _font(15, bold=True), _font(20, bold=True)
    title = page.get("title", "").replace(" - YouTube", "")
    if not scrolled and any(e.get("zone") == "player" for e in els):  # the video, its controls; its title
        d.rectangle((24, 64, 880, 560), fill=PLAYER)
        d.text((24, 572), _fit(d, title, big, 850), fill=TEXT, font=big)
    for j, (x0, y0, x1, y1) in boxes.items():
        e, name, zone = els[j], els[j]["name"], els[j].get("zone", "")
        text_x = x0 + 26  # past its label
        if "Now playing" in name:
            d.rectangle((x0, y0, x1, y1), fill=CARD)
            d.text((x1 - 60, y1 - 20), name.split(" Now")[0].split(",")[0].replace(" minutes", " min"), fill=TEXT,
                   font=small)
        elif zone == "ad" and e["kind"] == "link":
            d.rectangle((x0, y0, x1, y1), fill=(40, 52, 40))
            for k, line in enumerate(_wrap(d, name, bold, x1 - x0 - 40)):
                d.text((text_x, y0 + 30 + k * 20), line, fill=TEXT, font=bold)
        elif e["kind"] == "search box":
            d.rounded_rectangle((x0, y0, x1, y1), 18, outline=(80, 80, 80), fill=(18, 18, 18))
            d.text((text_x, y0 + 9), name, fill=DIM, font=body)
        elif e["kind"] == "tab":
            d.rounded_rectangle((x0, y0, x1, y1), 8, fill=(39, 39, 39))
            d.text((text_x, y0 + 8), name, fill=TEXT, font=small)
        elif e["kind"] == "slider":
            mid = (y0 + y1) // 2
            d.rectangle((x0, mid - 2, x1, mid + 2), fill=(200, 40, 40) if "Seek" in name else TEXT)
        elif name.startswith("Go to channel"):
            d.ellipse((x0, y0, x1, y1), fill=(90, 90, 120))
        elif name in ICONS and zone == "player":
            d.text((text_x + 2, y0 + 8), ICONS[name], fill=TEXT, font=bold)
        elif name in ("Action menu", "My Ad Centre"):
            d.text((x0 + 8, y0), "⋮", fill=TEXT, font=bold)
        elif "watch" in (e.get("href") or "") and y1 - y0 >= 40:  # a card's title
            words = name.rsplit(" ", 4)[0] if "minutes" in name else name
            for k, line in enumerate(_wrap(d, words, bold, x1 - text_x)):
                d.text((text_x, y0 + k * 19), line, fill=TEXT, font=bold)
        else:
            font = small if zone in ("player", "under", "next") else body
            d.text((text_x, y0 + 7), _fit(d, name.split(" (")[0], font, max(x1 - text_x, 20)),
                   fill=DIM if e["kind"] == "link" and zone != "side" else TEXT, font=font)
    for index, label in pairs:  # the yellow labels, as the extension draws them
        if index in boxes:
            x0, y0 = boxes[index][:2]
            wide = int(d.textlength(label, font=bold)) + 8
            d.rectangle((x0, y0, x0 + wide, y0 + 20), fill=YELLOW)
            d.text((x0 + 4, y0 + 1), label, fill=(0, 0, 0), font=bold)
    out = io.BytesIO()
    img.save(out, "JPEG", quality=70)
    return out.getvalue()
