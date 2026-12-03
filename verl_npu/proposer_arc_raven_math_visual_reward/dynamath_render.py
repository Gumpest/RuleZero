"""Trusted rendering and exact answer oracle for the DynaMath-style DSL."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import random
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .dynamath_dsl import PALETTES, VALUE_BANDS, normalize_spec


COLORS = {
    "blue": (42, 105, 180),
    "green": (45, 140, 92),
    "orange": (220, 119, 35),
    "purple": (126, 87, 194),
}
QUESTION_BY_TOPIC = {
    "geometry": "Infer the hidden numerical rule from the demonstrations and apply it to this geometry diagram.",
    "chart": "Infer the hidden numerical rule from the demonstrations and apply it to this chart.",
    "function": "Infer the hidden numerical rule from the demonstrations and apply it to this coordinate graph.",
}


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _png(image: Image.Image) -> tuple[str, str]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    payload = buffer.getvalue()
    return base64.b64encode(payload).decode("ascii"), hashlib.sha256(payload).hexdigest()


def _canvas(spec: dict[str, Any], title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    size = (640, 420) if spec["layout"] == "plain" else (640, 460)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((8, 8, size[0] - 9, size[1] - 9), radius=12, outline=(80, 87, 98), width=2)
    draw.text((24, 20), title, fill=(31, 37, 48), font=_font(22))
    return image, draw


def _dimension(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], label: str) -> None:
    draw.line((start, end), fill=(45, 48, 54), width=2)
    sx, sy = start
    ex, ey = end
    if sy == ey:
        draw.line((sx, sy - 6, sx, sy + 6), fill=(45, 48, 54), width=2)
        draw.line((ex, ey - 6, ex, ey + 6), fill=(45, 48, 54), width=2)
        draw.text(((sx + ex) // 2 - 20, sy + 8), label, fill="black", font=_font(20))
    else:
        draw.line((sx - 6, sy, sx + 6, sy), fill=(45, 48, 54), width=2)
        draw.line((ex - 6, ey, ex + 6, ey), fill=(45, 48, 54), width=2)
        draw.text((sx + 10, (sy + ey) // 2 - 10), label, fill="black", font=_font(20))


def _geometry_scene(spec: dict[str, Any], rng: random.Random) -> tuple[Image.Image, int, dict[str, Any]]:
    low, high = VALUE_BANDS[spec["value_band"]]
    color = COLORS[spec["palette"]]
    rule = spec["rule"]
    image, draw = _canvas(spec, "Geometry relation")
    if rule in {"rectangle_area", "rectangle_perimeter"}:
        width = rng.randint(low, high)
        height = rng.randint(low, high)
        while height == width:
            height = rng.randint(low, high)
        scale = min(310 / width, 210 / height)
        pixel_w = max(120, round(width * scale))
        pixel_h = max(90, round(height * scale))
        left = (640 - pixel_w) // 2
        top = 105 + (220 - pixel_h) // 2
        draw.rectangle((left, top, left + pixel_w, top + pixel_h), fill=color, outline=(20, 24, 31), width=3)
        _dimension(draw, (left, top - 18), (left + pixel_w, top - 18), f"w = {width}")
        _dimension(draw, (left - 18, top), (left - 18, top + pixel_h), f"h = {height}")
        metric = width * height if rule == "rectangle_area" else 2 * (width + height)
        scene = {"width": width, "height": height}
    elif rule == "triangle_area":
        base = rng.randint(low, high)
        height = rng.randint(low, high)
        if (base * height) % 2:
            base += 1
        x0, y0 = 165, 340
        x1, y1 = 490, 340
        apex = (rng.randint(250, 400), 105)
        draw.polygon(((x0, y0), (x1, y1), apex), fill=color, outline=(20, 24, 31))
        draw.line((apex, (apex[0], y0)), fill=(40, 44, 52), width=2)
        draw.text((apex[0] + 8, 210), f"h = {height}", fill="black", font=_font(20))
        _dimension(draw, (x0, 365), (x1, 365), f"b = {base}")
        metric = base * height // 2
        scene = {"base": base, "height": height}
    elif rule == "right_triangle_hypotenuse":
        triples = ((3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25))
        a, b, c = rng.choice(triples)
        scale = 1 if spec["value_band"] == "small" else (2 if spec["value_band"] == "medium" else 3)
        a, b, c = a * scale, b * scale, c * scale
        p0, p1, p2 = (165, 340), (495, 340), (165, 105)
        draw.polygon((p0, p1, p2), fill=color, outline=(20, 24, 31))
        draw.rectangle((165, 316, 189, 340), outline="white", width=3)
        draw.text((275, 352), f"leg = {b}", fill="black", font=_font(20))
        draw.text((55, 215), f"leg = {a}", fill="black", font=_font(20))
        draw.text((330, 190), "?", fill=(150, 25, 35), font=_font(28))
        metric = c
        scene = {"leg_a": a, "leg_b": b}
    else:  # normalize_spec makes this defensive branch unreachable.
        raise ValueError(f"unsupported geometry rule: {rule}")
    return image, int(metric), scene


def _chart_values(rule: str, low: int, high: int, rng: random.Random) -> list[int]:
    for _ in range(100):
        values = [rng.randint(low, high) for _ in range(4)]
        if rule == "bar_mean":
            remainder = sum(values[:3]) % 4
            candidates = [value for value in range(low, high + 1) if value % 4 == (-remainder) % 4]
            if not candidates:
                continue
            values[3] = rng.choice(candidates)
        if len(set(values)) >= 3:
            return values
    raise ValueError("could not sample a non-degenerate bar chart")


def _chart_scene(spec: dict[str, Any], rng: random.Random) -> tuple[Image.Image, int, dict[str, Any]]:
    low, high = VALUE_BANDS[spec["value_band"]]
    values = _chart_values(spec["rule"], low, high, rng)
    image, draw = _canvas(spec, "Four-category chart")
    color = COLORS[spec["palette"]]
    axis_left, axis_top, axis_right, axis_bottom = 90, 85, 585, 360
    draw.line((axis_left, axis_top, axis_left, axis_bottom), fill=(35, 39, 46), width=3)
    draw.line((axis_left, axis_bottom, axis_right, axis_bottom), fill=(35, 39, 46), width=3)
    if spec["layout"] == "grid":
        for y in range(axis_top + 35, axis_bottom, 45):
            draw.line((axis_left, y, axis_right, y), fill=(220, 224, 231), width=1)
    max_value = max(values)
    labels = "ABCD"
    bar_width = 72
    for index, value in enumerate(values):
        x = axis_left + 45 + index * 112
        height = round(220 * value / max_value)
        draw.rectangle((x, axis_bottom - height, x + bar_width, axis_bottom), fill=color, outline=(30, 34, 41), width=2)
        draw.text((x + 25, axis_bottom + 12), labels[index], fill="black", font=_font(20))
        draw.text((x + 20, axis_bottom - height - 27), str(value), fill="black", font=_font(20))
    rule = spec["rule"]
    if rule == "bar_sum":
        metric = sum(values)
    elif rule == "bar_range":
        metric = max(values) - min(values)
    elif rule == "bar_max":
        metric = max(values)
    elif rule == "bar_mean":
        metric = sum(values) // len(values)
    else:
        raise ValueError(f"unsupported chart rule: {rule}")
    return image, int(metric), {"values": values}


def _function_scene(spec: dict[str, Any], rng: random.Random) -> tuple[Image.Image, int, dict[str, Any]]:
    image, draw = _canvas(spec, "Coordinate graph")
    color = COLORS[spec["palette"]]
    origin = (320, 250)
    unit = 34 if spec["value_band"] != "large" else 28
    draw.line((65, origin[1], 590, origin[1]), fill=(35, 39, 46), width=2)
    draw.line((origin[0], 75, origin[0], 405), fill=(35, 39, 46), width=2)
    if spec["layout"] == "grid":
        for value in range(-7, 8):
            x = origin[0] + value * unit
            y = origin[1] + value * unit
            draw.line((x, 80, x, 400), fill=(226, 229, 234), width=1)
            draw.line((70, y, 585, y), fill=(226, 229, 234), width=1)
    slopes = (-4, -3, -2, -1, 1, 2, 3, 4)
    slope = rng.choice(slopes)
    intercept = rng.randint(-4, 4)
    visible_x = [x for x in range(-3, 4) if -4 <= slope * x + intercept <= 4]
    if len(visible_x) < 2:
        raise ValueError("line parameters did not provide two visible labeled points")
    target_x = rng.choice(visible_x)
    x_min = max(-7, math.ceil((-5 - intercept) / slope) if slope > 0 else math.ceil((5 - intercept) / slope))
    x_max = min(7, math.floor((5 - intercept) / slope) if slope > 0 else math.floor((-5 - intercept) / slope))
    if x_min >= x_max:
        x_min, x_max = -2, 2

    def point(x: int) -> tuple[int, int]:
        return origin[0] + x * unit, origin[1] - (slope * x + intercept) * unit

    draw.line((point(x_min), point(x_max)), fill=color, width=4)
    reference_x = next(x for x in visible_x if x != target_x)
    for x, label in ((reference_x, "P"), (target_x, "Q")):
        px, py = point(x)
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=(170, 28, 42))
        draw.text((px + 8, py - 20), f"{label}({x}, {slope * x + intercept})", fill="black", font=_font(16))
    rule = spec["rule"]
    if rule == "line_slope":
        metric = slope
    elif rule == "line_intercept":
        metric = intercept
    elif rule == "line_value":
        metric = slope * target_x + intercept
    else:
        raise ValueError(f"unsupported function rule: {rule}")
    return image, int(metric), {"slope": slope, "intercept": intercept, "target_x": target_x}


def _instance(spec: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    if spec["topic"] == "geometry":
        image, metric, scene = _geometry_scene(spec, rng)
    elif spec["topic"] == "chart":
        image, metric, scene = _chart_scene(spec, rng)
    else:
        image, metric, scene = _function_scene(spec, rng)
    answer = spec["multiplier"] * metric + spec["offset"]
    encoded, image_hash = _png(image)
    if len(set(image.getdata())) < 3:
        raise ValueError("renderer produced a visually degenerate image")
    return {
        "question": QUESTION_BY_TOPIC[spec["topic"]],
        "answer": str(answer),
        "image_png": encoded,
        "image_sha256": image_hash,
        "metric": metric,
        "scene": scene,
    }


def render_bundle(spec: dict[str, Any], seed: int, demo_count: int = 3) -> dict[str, Any]:
    """Render distinct demonstrations and one query for a fixed rule family."""

    clean = normalize_spec(spec)
    if isinstance(demo_count, bool) or not isinstance(demo_count, int) or not 2 <= demo_count <= 5:
        raise ValueError("demo_count must be an integer in [2, 5]")
    rng = random.Random(int(seed))
    instances: list[dict[str, Any]] = []
    seen_answers: set[str] = set()
    seen_images: set[str] = set()
    for _ in range(200):
        item = _instance(clean, rng)
        if item["answer"] in seen_answers or item["image_sha256"] in seen_images:
            continue
        instances.append(item)
        seen_answers.add(item["answer"])
        seen_images.add(item["image_sha256"])
        if len(instances) == demo_count + 1:
            break
    if len(instances) != demo_count + 1:
        raise ValueError("could not generate distinct demo/query answers for this family")
    canonical = {
        "spec": clean,
        "seed": int(seed),
        "instances": [
            {
                "question": item["question"],
                "answer": item["answer"],
                "image_sha256": item["image_sha256"],
                "metric": item["metric"],
                "scene": item["scene"],
            }
            for item in instances
        ],
    }
    bundle_hash = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "topic": clean["topic"],
        "rule": clean["rule"],
        "demos": instances[:demo_count],
        "query": instances[demo_count],
        "bundle_hash": bundle_hash,
    }


def style_counterfactual(spec: dict[str, Any], seed: int, demo_count: int = 3) -> dict[str, Any]:
    """Change only the palette and prove that answers are invariant."""

    clean = normalize_spec(spec)
    palettes = list(PALETTES)
    index = (palettes.index(clean["palette"]) + 1) % len(palettes)
    changed = {**clean, "palette": palettes[index]}
    original = render_bundle(clean, seed, demo_count)
    counterfactual = render_bundle(changed, seed, demo_count)
    original_answers = [item["answer"] for item in original["demos"]] + [original["query"]["answer"]]
    changed_answers = [item["answer"] for item in counterfactual["demos"]] + [counterfactual["query"]["answer"]]
    original_images = [item["image_sha256"] for item in original["demos"]] + [original["query"]["image_sha256"]]
    changed_images = [item["image_sha256"] for item in counterfactual["demos"]] + [counterfactual["query"]["image_sha256"]]
    if original_answers != changed_answers:
        raise ValueError("style-only counterfactual changed a trusted answer")
    if any(left == right for left, right in zip(original_images, changed_images, strict=True)):
        raise ValueError("palette counterfactual did not change every rendered image")
    return {
        "original_palette": clean["palette"],
        "counterfactual_palette": changed["palette"],
        "answers_invariant": True,
        "images_changed": True,
    }
