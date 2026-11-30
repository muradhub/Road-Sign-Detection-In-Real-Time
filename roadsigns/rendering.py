"""Drawing detections: boxes with readable label cards, numbered badges and an optional side panel.

Sizes scale with the frame (one "unit" = 1 px on a 1080p frame), so the overlay looks the same on a 720p dashcam
clip and a 12 MP photo.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .classes import GROUP_COLORS, group_color, unknown_class
from .geometry import intersection_area

CARD_BG = (16, 18, 24)
PANEL_BG = (24, 26, 33)
TEXT = (255, 255, 255)
SUBTEXT = (196, 202, 214)
FOOTER = (130, 136, 150)
DIVIDER = (70, 74, 86)
DARK_TEXT_ON = GROUP_COLORS["2"]  # yellow priority signs need dark text for contrast


# --------------------------------------------------------------------------------------------- fonts and text
@lru_cache(maxsize=64)
def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """A scalable font in the requested size: DejaVu Sans if available, then common OS fonts, then Pillow's own."""
    names = ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"] if bold else ["DejaVuSans.ttf"]
    candidates: list[str | Path] = []
    try:
        import matplotlib  # ships DejaVu Sans; optional

        candidates += [Path(matplotlib.get_data_path()) / "fonts" / "ttf" / n for n in names]
    except ImportError:
        pass
    candidates += [f"/usr/share/fonts/truetype/dejavu/{n}" for n in names]
    if bold:
        candidates += ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/Library/Fonts/Arial Bold.ttf"]
    candidates += ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/Library/Fonts/Arial.ttf",
                   "/System/Library/Fonts/Helvetica.ttc"]
    for candidate in candidates:
        try:
            return ImageFont.truetype(str(candidate), int(size))
        except OSError:
            continue
    return ImageFont.load_default(size=int(size))


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> float:
    left, _, right, _ = draw.textbbox((0, 0), text, font=font)
    return right - left


def _line_height(font) -> int:
    ascent, descent = font.getmetrics()
    return ascent + descent


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: float, max_lines: int = 2) -> list[str]:
    """Word-wrap ``text`` to ``max_width`` pixels, truncating with an ellipsis beyond ``max_lines``."""
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if not current or _text_width(draw, candidate, font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] += " …"
    fitted = []
    for line in lines:  # a single long word can still be too wide
        while _text_width(draw, line, font) > max_width and len(line) > 4:
            line = line[:-2].rstrip() + "…"
        fitted.append(line)
    return fitted


def _unit(width: int, height: int) -> float:
    """Size unit: 1.0 for a 1080p frame (short side 1080 px)."""
    return max(0.3, min(width, height) / 1080.0)


def _sanitize_boxes(boxes, width: int, height: int) -> np.ndarray:
    """Order corners, clip to the image and enforce a minimum size (tracker extrapolation can overshoot)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4).copy()
    boxes[:, [0, 2]] = np.sort(boxes[:, [0, 2]], axis=1).clip(0, width - 1)
    boxes[:, [1, 3]] = np.sort(boxes[:, [1, 3]], axis=1).clip(0, height - 1)
    boxes[:, 2] = np.maximum(boxes[:, 2], boxes[:, 0] + 2)
    boxes[:, 3] = np.maximum(boxes[:, 3], boxes[:, 1] + 2)
    return boxes


# --------------------------------------------------------------------------------------------- frame overlay
def draw_detections(image_rgb: np.ndarray, boxes, classes: dict[int, dict], class_ids, scores=None,
                    status: str | None = None, badges=None, show_names: bool = True,
                    ui_scale: float = 1.0) -> np.ndarray:
    """Draw boxes and label cards onto a copy of ``image_rgb``.

    Each label card (dark background, white text, coloured accent for the sign group) is placed next to its box,
    choosing among candidate positions the one that overlaps other cards and boxes the least. In crowded scenes a
    card may be pushed further away; a leader line then connects it to its box.

    Args:
        badges: optional numbers drawn on the boxes (used with ``show_names=False`` for the side-panel layout).
        status: optional small status line in the top-left corner (e.g. the gate decision).

    Returns:
        A new RGB uint8 array of the same size as the input.
    """
    base = Image.fromarray(np.ascontiguousarray(image_rgb)).convert("RGBA")
    width, height = base.size
    u = _unit(width, height) * ui_scale
    line_w = max(2, round(3.2 * u))
    font_main, font_sub = get_font(max(12, round(25 * u)), bold=True), get_font(max(10, round(20 * u)))
    pad, accent_w = max(3, round(9 * u)), max(3, round(7 * u))
    radius, gap = max(2, round(8 * u)), max(2, round(5 * u))
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    boxes = _sanitize_boxes(boxes, width, height)
    n = len(boxes)
    infos = [classes.get(int(c), unknown_class(int(c))) for c in class_ids]
    colors = [group_color(info) for info in infos]

    for (x1, y1, x2, y2), color in zip(boxes, colors):  # dark halo + coloured frame: visible on any background
        outer = [x1 - line_w, y1 - line_w, x2 + line_w, y2 + line_w]
        draw.rounded_rectangle(outer, radius=radius, outline=(0, 0, 0, 150), width=line_w * 2 + 2)
        draw.rounded_rectangle(outer, radius=radius, outline=color + (255,), width=line_w)

    placed: list[tuple[float, float, float, float]] = []
    if show_names and n:
        # Most confident signs choose their card position first.
        order = np.argsort(-(np.asarray(scores) if scores is not None else -np.arange(n)))
        max_card_w = max(round(0.16 * width), min(round(0.3 * width), round(520 * u)))
        for i in order:
            x1, y1, x2, y2 = boxes[i]
            info = infos[i]
            title_lines = wrap_text(draw, f"{info['code']}  {info['name']}", font_main, max_card_w)
            sub_lines = [f"{float(scores[i]):.0%}"] if scores is not None else []
            text_w = max([_text_width(draw, t, font_main) for t in title_lines] +
                         [_text_width(draw, t, font_sub) for t in sub_lines])
            text_h = len(title_lines) * _line_height(font_main) + len(sub_lines) * _line_height(font_sub)
            card_w, card_h = accent_w + 2 * pad + text_w, 2 * pad + text_h

            # Candidate positions: above/below/beside the box, then stacked further out for crowded scenes.
            anchors = [(x1 - line_w, y1 - line_w - gap - card_h), (x1 - line_w, y2 + line_w + gap),
                       (x2 + line_w - card_w, y1 - line_w - gap - card_h), (x2 + line_w - card_w, y2 + line_w + gap),
                       (x2 + line_w + gap, y1 - line_w), (x1 - line_w - gap - card_w, y1 - line_w)]
            step = card_h + gap
            candidates = anchors + [(ax + sx * (card_w + gap), ay + sy * step)
                                    for k in range(1, 7) for sy in (-k, k) for sx in (0, -1, 1)
                                    for ax, ay in anchors[:2]]
            best, best_cost, card_area = None, None, float(card_w * card_h)
            for k, (cx, cy) in enumerate(candidates):
                cx, cy = min(max(0, cx), width - card_w), min(max(0, cy), height - card_h)
                rect = (cx, cy, cx + card_w, cy + card_h)
                distance = max(rect[0] - x2, x1 - rect[2], 0) + max(rect[1] - y2, y1 - rect[3], 0)
                cost = (1000 * sum(intersection_area(rect, p) for p in placed) / card_area      # never cover cards
                        + 60 * sum(intersection_area(rect, boxes[j]) for j in range(n)) / card_area  # avoid boxes
                        + distance / card_h                                                    # stay close
                        + k * 1e-3)                                                            # prefer early anchors
                if best_cost is None or cost < best_cost:
                    best, best_cost = rect, cost
            placed.append(best)
            cx, cy, cx2, cy2 = best

            if max(cx - x2, x1 - cx2, 0) + max(cy - y2, y1 - cy2, 0) > 3 * gap:  # card is away from its box
                mx, my = (cx + cx2) / 2, (cy + cy2) / 2
                bx, by = min(max(mx, x1), x2), min(max(my, y1), y2)                          # nearest point on box
                px, py = min(max((x1 + x2) / 2, cx), cx2), min(max((y1 + y2) / 2, cy), cy2)  # nearest point on card
                draw.line([px, py, bx, by], fill=colors[i] + (255,), width=max(2, line_w // 2 + 1))
            draw.rounded_rectangle(best, radius=radius, fill=CARD_BG + (222,))
            draw.rounded_rectangle([cx, cy, cx + accent_w + radius, cy2], radius=radius, fill=colors[i] + (255,))
            draw.rectangle([cx + accent_w, cy, cx + accent_w + radius, cy2], fill=CARD_BG + (222,))
            ty = cy + pad
            for text in title_lines:
                draw.text((cx + accent_w + pad, ty), text, font=font_main, fill=TEXT + (255,))
                ty += _line_height(font_main)
            for text in sub_lines:
                draw.text((cx + accent_w + pad, ty), text, font=font_sub, fill=SUBTEXT + (255,))
                ty += _line_height(font_sub)

    if badges is not None:  # numbered badges linking boxes to the side panel
        font_badge = get_font(max(11, round(24 * u)), bold=True)
        r = max(9, round(19 * u))
        for box, color, num in zip(boxes, colors, badges):
            cx, cy = min(max(r, box[0] - line_w), width - r), min(max(r, box[1] - line_w), height - r)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color + (255,), outline=(0, 0, 0, 200),
                         width=max(1, line_w // 2))
            text = str(num)
            text_color = (0, 0, 0, 255) if color == DARK_TEXT_ON else TEXT + (255,)
            draw.text((cx - _text_width(draw, text, font_badge) / 2, cy - _line_height(font_badge) / 2), text,
                      font=font_badge, fill=text_color)

    if status:
        font_status = get_font(max(10, round(20 * u)))
        x = y = round(14 * u)
        tw, th = _text_width(draw, status, font_status), _line_height(font_status)
        draw.rounded_rectangle([x, y, x + tw + 2 * pad, y + th + pad], radius=radius, fill=CARD_BG + (190,))
        draw.text((x + pad, y + pad / 2), status, font=font_status, fill=SUBTEXT + (255,))
    return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"))


# --------------------------------------------------------------------------------------------- side panel
def sign_crop(image_rgb: np.ndarray, box, size: int) -> np.ndarray:
    """Square crop around a sign (with some context), resized to ``size`` x ``size``."""
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    side = max(x2 - x1, y2 - y1) * 1.45 + 4
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    right, bottom = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = image_rgb[top:bottom, left:right]
    if crop.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    sq_side = max(crop.shape[:2])  # centre the crop on a black square (it may be cut at the image border)
    square = np.zeros((sq_side, sq_side, 3), np.uint8)
    oy, ox = (sq_side - crop.shape[0]) // 2, (sq_side - crop.shape[1]) // 2
    square[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    interpolation = cv2.INTER_CUBIC if sq_side < size else cv2.INTER_AREA
    return cv2.resize(square, (size, size), interpolation=interpolation)


def render_panel(frame_rgb: np.ndarray, entries: list[dict], classes: dict[int, dict],
                 footer: str | None = None) -> np.ndarray:
    """Append a side panel listing detected signs: zoomed crop, badge number, code, name and confidence.

    ``entries`` come from :meth:`roadsigns.tracking.SignMemory.entries`; signs no longer in view are faded.
    """
    height, width = frame_rgb.shape[:2]
    u = _unit(width, height)
    panel_w = round(max(260, 600 * u)) // 2 * 2  # even width keeps the video encoder happy
    panel = Image.new("RGB", (panel_w, height), PANEL_BG)
    draw = ImageDraw.Draw(panel)
    margin = round(22 * u)
    font_title = get_font(max(13, round(32 * u)), bold=True)
    font_code = get_font(max(11, round(24 * u)), bold=True)
    font_name = get_font(max(11, round(25 * u)), bold=True)
    font_sub = get_font(max(10, round(20 * u)))

    y = margin
    draw.text((margin, y), "Detected road signs", font=font_title, fill=TEXT)
    y += _line_height(font_title) + round(10 * u)
    draw.line([margin, y, panel_w - margin, y], fill=DIVIDER, width=max(1, round(2 * u)))
    y += round(16 * u)

    thumb = round(150 * u)
    bottom = height - margin - (_line_height(font_sub) + round(10 * u) if footer else 0)
    if not entries:
        draw.text((margin, y), "—", font=font_name, fill=SUBTEXT)
    for entry in entries:
        info = classes.get(int(entry["cls"]), unknown_class(int(entry["cls"])))
        color = group_color(info)
        text_x = margin + thumb + round(18 * u)
        name_lines = wrap_text(draw, info["name"], font_name, panel_w - margin - text_x, 2)
        text_h = _line_height(font_code) + len(name_lines) * _line_height(font_name) + round(16 * u)
        row_h = max(thumb, text_h)
        if y + row_h > bottom:
            break

        alpha = 1.0 if entry.get("active", True) else 0.45  # fade signs that left the view

        def fade(c, alpha=alpha):
            return tuple(int(PANEL_BG[k] + (c[k] - PANEL_BG[k]) * alpha) for k in range(3))

        crop = Image.fromarray(entry["crop"]).resize((thumb, thumb))
        if alpha < 1:
            crop = Image.blend(Image.new("RGB", (thumb, thumb), PANEL_BG), crop, alpha)
        mask = Image.new("L", (thumb, thumb), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, thumb - 1, thumb - 1], radius=round(12 * u), fill=255)
        panel.paste(crop, (margin, y), mask)
        draw.rounded_rectangle([margin, y, margin + thumb - 1, y + thumb - 1], radius=round(12 * u),
                               outline=fade(color), width=max(2, round(4 * u)))

        r = round(17 * u)  # badge number in the crop's top-left corner
        bx, by = margin - r // 2, y - r // 2
        draw.ellipse([bx, by, bx + 2 * r, by + 2 * r], fill=fade(color))
        num = str(entry.get("num", ""))
        draw.text((bx + r - _text_width(draw, num, font_code) / 2, by + r - _line_height(font_code) / 2), num,
                  font=font_code, fill=(0, 0, 0) if color == DARK_TEXT_ON else fade(TEXT))

        ty = y
        draw.text((text_x, ty), str(info["code"]), font=font_code, fill=fade(color))
        conf = f"{entry['score']:.0%}"
        draw.text((panel_w - margin - _text_width(draw, conf, font_sub),
                   ty + (_line_height(font_code) - _line_height(font_sub))), conf, font=font_sub, fill=fade(SUBTEXT))
        ty += _line_height(font_code)
        for text in name_lines:
            draw.text((text_x, ty), text, font=font_name, fill=fade(TEXT))
            ty += _line_height(font_name)
        y += row_h + round(20 * u)

    if footer:
        draw.text((margin, height - margin - _line_height(font_sub)), footer, font=font_sub, fill=FOOTER)
    return np.concatenate([np.asarray(frame_rgb), np.asarray(panel)], axis=1)
