"""Serializable DSL for policy-generated dynamic visual mathematics tasks.

The policy selects a stable mathematical family.  A trusted renderer samples
the concrete values, draws the images, and computes every answer.  Generated
programs therefore cannot smuggle an arbitrary answer into a task.
"""

from __future__ import annotations

from typing import Any


TOPIC_RULES = {
    "geometry": (
        "rectangle_area",
        "rectangle_perimeter",
        "triangle_area",
        "right_triangle_hypotenuse",
    ),
    "chart": (
        "bar_sum",
        "bar_range",
        "bar_max",
        "bar_mean",
    ),
    "function": (
        "line_slope",
        "line_intercept",
        "line_value",
    ),
}

VALUE_BANDS = {
    "small": (2, 7),
    "medium": (4, 12),
    "large": (8, 18),
}
PALETTES = ("blue", "green", "orange", "purple")
LAYOUTS = ("plain", "grid")
MULTIPLIERS = (-3, -2, -1, 1, 2, 3)
MIN_OFFSET = -12
MAX_OFFSET = 12


def math_task(
    topic: str,
    rule: str,
    multiplier: int = 1,
    offset: int = 0,
    value_band: str = "medium",
    palette: str = "blue",
    layout: str = "plain",
) -> dict[str, Any]:
    """Describe one hidden visual-math rule family.

    ``multiplier`` and ``offset`` create an auditable latent transfer rule:
    ``answer = multiplier * visual_metric + offset``.  The visual metric is
    always computed by the trusted renderer from the selected named rule.
    """

    return {
        "topic": topic,
        "rule": rule,
        "multiplier": multiplier,
        "offset": offset,
        "value_band": value_band,
        "palette": palette,
        "layout": layout,
    }


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def normalize_spec(value: Any) -> dict[str, Any]:
    """Validate and canonicalize one result returned by ``build_task``."""

    if not isinstance(value, dict):
        raise ValueError("build_task(rng) must return math_task(...)")
    expected = {
        "topic", "rule", "multiplier", "offset", "value_band", "palette", "layout"
    }
    if set(value) != expected:
        missing = sorted(expected - set(value))
        extra = sorted(set(value) - expected)
        raise ValueError(f"math_task fields mismatch; missing={missing}, extra={extra}")
    topic = value["topic"]
    if topic not in TOPIC_RULES:
        raise ValueError(f"unsupported DynaMath topic: {topic!r}")
    rule = value["rule"]
    if rule not in TOPIC_RULES[topic]:
        raise ValueError(f"rule {rule!r} does not belong to topic {topic!r}")
    multiplier = _integer(value["multiplier"], "multiplier")
    if multiplier not in MULTIPLIERS:
        raise ValueError(f"multiplier must be one of {MULTIPLIERS}")
    offset = _integer(value["offset"], "offset")
    if not MIN_OFFSET <= offset <= MAX_OFFSET:
        raise ValueError(f"offset must be in [{MIN_OFFSET}, {MAX_OFFSET}]")
    value_band = value["value_band"]
    if value_band not in VALUE_BANDS:
        raise ValueError(f"value_band must be one of {tuple(VALUE_BANDS)}")
    palette = value["palette"]
    if palette not in PALETTES:
        raise ValueError(f"palette must be one of {PALETTES}")
    layout = value["layout"]
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    return {
        "topic": topic,
        "rule": rule,
        "multiplier": multiplier,
        "offset": offset,
        "value_band": value_band,
        "palette": palette,
        "layout": layout,
    }


def semantic_family(spec: dict[str, Any]) -> dict[str, Any]:
    """Return the mathematical relation, excluding nuisance rendering style."""

    clean = normalize_spec(spec)
    return {
        key: clean[key]
        for key in ("topic", "rule", "multiplier", "offset", "value_band")
    }


def rule_family(spec: dict[str, Any]) -> dict[str, Any]:
    """Return the complete family used for balancing and exact deduplication."""

    return normalize_spec(spec)
