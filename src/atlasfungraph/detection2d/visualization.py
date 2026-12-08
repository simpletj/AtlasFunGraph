"""Draw object and part detections in separate native-resolution panels."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detection import mask_box

COLORS = {"object": (83, 217, 174), "part": (255, 191, 76)}


def render_detections(rgb, detections):
    height, width = rgb.shape[:2]
    font_size = max(12, round(max(height, width) / 80))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=font_size)
    except OSError:
        font = ImageFont.load_default()
    header, gutter = font_size + 14, 8
    canvas = Image.new("RGB", (2 * width + gutter, height + header), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    for column, (kind, title) in enumerate((("object", "Objects"), ("part", "Parts"))):
        x = column * (width + gutter)
        color = COLORS[kind]
        draw.text((x + 8, 5), title, font=font, fill=color)
        panel = render_panel(rgb, [item for item in detections if item.kind == kind], color, font)
        canvas.paste(panel, (x, header))
    return canvas


def render_panel(rgb, detections, color, font):
    pixels = rgb.copy()
    boxes = []
    for item in detections:
        x0, y0, x1, y1 = mask_box(item.mask)
        region = pixels[y0:y1, x0:x1]
        mask = item.mask[y0:y1, x0:x1]
        region[mask] = (region[mask].astype(np.uint16) * 3 + color) // 4
        boxes.append((x0, y0, x1, y1, f"{item.category} {item.score:.2f}"))

    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    longest = max(image.size)
    line_width = max(1, round(longest / 640))
    for x0, y0, x1, y1, text in boxes:
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=color, width=line_width)
        try:
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        except UnicodeEncodeError:
            text = text.encode("latin-1", errors="replace").decode("latin-1")
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        width, height = right - left + 6, bottom - top + 4
        origin_x = max(0, min(x0, image.width - width))
        origin_y = max(0, y0 - height)
        draw.rectangle((origin_x, origin_y, origin_x + width, origin_y + height), fill=color)
        draw.text((origin_x + 3 - left, origin_y + 2 - top), text, font=font, fill=(15, 23, 42))
    return image
