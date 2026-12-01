"""Screenshots for the evals' made-up pages (app/canned_browser.py): drawn, not captured, so the
step model sees a page laid out as YouTube lays one out, with each thing it can pick numbered on
a yellow label at its top left, as the extension marks a real one. Without them the made-up
pages were text alone, harder than live, where every step has a screenshot.

Laid out from the elements: the masthead (logo, search box, buttons) and its tabs; a video's
tile (picture, title, channel) where its picture link reads "... Now playing"; a video's page,
the player with its buttons and the row under it. What's "further down" isn't on screen."""

from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG, CARD, TEXT, DIM, YELLOW = (15, 15, 15), (48, 48, 48), (241, 241, 241), (170, 170, 170), (255, 214, 0)


def _font(size: int, bold: bool = False):
    for name in (("arialbd.ttf" if bold else "arial.ttf"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wrap(d: ImageDraw.ImageDraw, text: str, font, width: int, lines: int = 2) -> list[str]:
    out, line = [], ""
    for word in text.split():
        if d.textlength(f"{line} {word}".strip(), font=font) <= width:
            line = f"{line} {word}".strip()
        else:
            out.append(line)
            line = word
            if len(out) == lines:
                break
    if len(out) < lines and line:
        out.append(line)
    return out


def _fit(d: ImageDraw.ImageDraw, text: str, font, width: int) -> str:
    """The text, cut to fit the width, with an ellipsis if it was cut."""
    if d.textlength(text, font=font) <= width:
        return text
    while text and d.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text.rstrip() + "…"


def layout(elements: list[dict]) -> dict[int, tuple[int, int, int, int]]:
    """Where each element on screen is drawn: its index -> (x0, y0, x1, y1)."""
    boxes: dict[int, tuple[int, int, int, int]] = {}
    i, n = 0, len(elements)
    # The masthead: the logo, the search box and its button, the rest of its buttons on the right.
    right = W - 24
    while i < n and elements[i]["kind"] in ("link", "button", "search box") and "Now playing" not in elements[i]["name"] \
            and elements[i]["kind"] != "tab" and i < 5:
        e = elements[i]
        if e["kind"] == "link" and "Home" in e["name"]:
            boxes[i] = (24, 14, 140, 46)
        elif e["kind"] == "search box":
            boxes[i] = (380, 12, 900, 48)
        elif e["name"] == "Search":
            boxes[i] = (900, 12, 964, 48)
        elif e["name"] == "Guide":
            boxes[i] = (150, 16, 180, 44)
        else:
            boxes[i] = (right - 100, 14, right, 46)
            right -= 110
        i += 1
    x = 24
    while i < n and elements[i]["kind"] == "tab":  # the chips under it
        boxes[i] = (x, 66, x + 110, 98)
        x += 122
        i += 1
    rest = elements[i:]
    if any(e["name"].startswith(("Pause", "Play")) for e in rest):  # a video's page: the player
        top, x = 70, 40
        for j, e in enumerate(rest, i):
            if e.get("below"):
                continue
            name = e["name"]
            if name.split(" (")[0] in ("Pause", "Play", "Mute", "Settings", "Full screen"):
                spot = {"Pause": 60, "Play": 60, "Mute": 120, "Settings": 1000, "Full screen": 1060}[name.split(" (")[0]]
                boxes[j] = (spot, top + 500, spot + 44, top + 540)
            else:
                width = 150 if e["kind"] == "link" else 130
                boxes[j] = (x, top + 600, x + width, top + 640)
                x += width + 10
        return boxes
    col, row, tile = 0, 0, None
    for j, e in enumerate(rest, i):
        if e.get("below"):
            continue
        if "Now playing" in e["name"]:  # a tile starts with its picture
            x0, y0 = 24 + col * 412, 116 + row * 300
            boxes[j] = (x0, y0, x0 + 396, y0 + 222)
            tile = (x0, y0)
            col += 1
            if col == 3:
                col, row = 0, row + 1
            continue
        if tile is None:
            continue
        x0, y0 = tile
        if e["kind"] == "link" and e["href"] and "watch" in e["href"]:
            boxes[j] = (x0 + 52, y0 + 232, x0 + 380, y0 + 274)
        elif e["name"] == "Action menu":
            boxes[j] = (x0 + 372, y0 + 232, x0 + 396, y0 + 256)
        elif e["name"].startswith("Go to channel"):
            boxes[j] = (x0, y0 + 232, x0 + 40, y0 + 272)
        else:  # the channel's name
            boxes[j] = (x0 + 52, y0 + 276, x0 + 260, y0 + 296)
    return boxes


def draw(page: dict, pairs: list[list]) -> bytes:
    """The page as a JPEG, each of `pairs` ([its index, the number given]) labelled."""
    els = page["elements"]
    boxes = layout(els)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    small, body, bold = _font(14), _font(16), _font(16, bold=True)
    for j, (x0, y0, x1, y1) in boxes.items():
        e, name = els[j], els[j]["name"]
        if "Now playing" in name:
            d.rectangle((x0, y0, x1, y1), fill=CARD)
            d.text((x1 - 70, y1 - 24), name.split(" Now")[0].split(",")[0], fill=TEXT, font=small)
        elif e["kind"] == "search box":
            d.rounded_rectangle((x0, y0, x1, y1), 18, outline=(80, 80, 80), fill=(18, 18, 18))
            d.text((x0 + 28, y0 + 9), name, fill=DIM, font=body)
        elif e["kind"] == "tab":
            d.rounded_rectangle((x0, y0, x1, y1), 8, fill=(39, 39, 39))
            d.text((x0 + 28, y0 + 7), name, fill=TEXT, font=small)
        elif e["kind"] == "link" and (e.get("href") or "").count("watch") and y1 - y0 > 30:
            for k, line in enumerate(_wrap(d, name.rsplit(" ", 4)[0] if "minutes" in name else name, bold,
                                           x1 - x0 - 28)):
                d.text((x0 + 28, y0 + k * 20), line, fill=TEXT, font=bold)
        elif name.startswith("Go to channel"):
            d.ellipse((x0, y0, x1, y1), fill=(90, 90, 120))
        elif name == "Action menu":
            d.text((x0 + 8, y0), "⋮", fill=TEXT, font=bold)
        else:
            d.text((x0 + 28, y0 + 4), _fit(d, name.split(" (")[0], body, x1 - x0 - 28),
                   fill=DIM if e["kind"] == "link" else TEXT, font=body)
    if any(els[j]["name"].startswith(("Pause", "Play")) for j in boxes):  # the player behind its buttons
        player = Image.new("RGB", (1200, 560), (25, 40, 60))
        img.paste(player, (40, 70))
        d = ImageDraw.Draw(img)
        d.text((60, 90), page.get("title", "").replace(" - YouTube", ""), fill=TEXT, font=_font(22, bold=True))
        for j, (x0, y0, x1, y1) in boxes.items():
            if y0 >= 560 and y1 <= 620:
                d.text((x0 + 22, y0 + 10), _fit(d, els[j]["name"].split(" (")[0], small, 80), fill=TEXT, font=small)
    for index, label in pairs:  # the yellow labels, as the extension draws them
        if index in boxes:
            x0, y0 = boxes[index][:2]
            wide = int(d.textlength(label, font=bold)) + 8
            d.rectangle((x0, y0, x0 + wide, y0 + 20), fill=YELLOW)
            d.text((x0 + 4, y0 + 1), label, fill=(0, 0, 0), font=bold)
    out = io.BytesIO()
    img.save(out, "JPEG", quality=70)
    return out.getvalue()
