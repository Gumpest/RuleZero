"""Small serializable DSL for policy-generated I-RAVEN-Mesh programs."""

from __future__ import annotations

from typing import Any

CONFIG_COMPONENTS = {
    "center_single": 1,
    "distribute_four": 1,
    "distribute_nine": 1,
    "left_center_single_right_center_single": 2,
    "up_center_single_down_center_single": 2,
    "in_center_single_out_center_single": 2,
    "in_distribute_four_out_center_single": 2,
}

ATTRIBUTES = ("Number", "Position", "Type", "Size", "Color")
RULES_BY_ATTRIBUTE = {
    "Number": {"Constant", "Progression", "Arithmetic", "Distribute_Three"},
    "Position": {"Constant", "Progression", "Arithmetic", "Distribute_Three"},
    "Type": {"Constant", "Progression", "Distribute_Three"},
    "Size": {"Constant", "Progression", "Arithmetic", "Distribute_Three"},
    "Color": {"Constant", "Progression", "Arithmetic", "Distribute_Three"},
}
PARAMETERS = {
    "Progression": {-2, -1, 1, 2},
    "Arithmetic": {-1, 1},
}


def rule(name: str, attribute: str, value: int | None = None) -> dict[str, Any]:
    """Describe one attribute rule; validation happens after program execution."""
    return {"name": name, "attribute": attribute, "value": value}


def component(
    number_position: dict[str, Any],
    type: dict[str, Any],
    size: dict[str, Any],
    color: dict[str, Any],
) -> dict[str, Any]:
    return {
        "number_position": number_position,
        "type": type,
        "size": size,
        "color": color,
    }


def raven_task(
    configuration: str,
    components: list[dict[str, Any]],
    mesh: dict[str, Any],
    distractors: list[str],
) -> dict[str, Any]:
    """Build a JSON-native task spec. The answer count is intentionally fixed."""
    return {
        "configuration": configuration,
        "components": components,
        "mesh": mesh,
        "distractors": distractors,
        "choices": 8,
    }


def _clean_rule(value: Any, expected_attribute: str | tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("each rule must be created with rule()")
    name = value.get("name")
    attribute = value.get("attribute")
    allowed_attributes = (expected_attribute,) if isinstance(expected_attribute, str) else expected_attribute
    if attribute not in allowed_attributes:
        raise ValueError(f"expected rule attribute in {allowed_attributes}, got {attribute!r}")
    if name not in RULES_BY_ATTRIBUTE[attribute]:
        raise ValueError(f"rule {name!r} is unsupported for {attribute}")
    parameter = value.get("value")
    if name in PARAMETERS:
        if isinstance(parameter, bool) or parameter not in PARAMETERS[name]:
            raise ValueError(f"{name} requires one of {sorted(PARAMETERS[name])}")
        parameter = int(parameter)
    elif parameter is not None:
        raise ValueError(f"{name} does not take a value")
    if name == "Constant" and attribute in {"Number", "Position"}:
        attribute = "Number/Position"
    return {"name": name, "attribute": attribute, "value": parameter}


def _clean_component(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"number_position", "type", "size", "color"}:
        raise ValueError("component() must define number_position, type, size, and color")
    return {
        "number_position": _clean_rule(value["number_position"], ("Number", "Position")),
        "type": _clean_rule(value["type"], "Type"),
        "size": _clean_rule(value["size"], "Size"),
        "color": _clean_rule(value["color"], "Color"),
    }


def normalize_spec(value: Any) -> dict[str, Any]:
    """Validate and canonicalize one generated DSL result."""
    if not isinstance(value, dict):
        raise ValueError("build_task(rng) must return raven_task(...)")
    if value.get("choices") != 8:
        raise ValueError("I-RAVEN-Mesh is fixed to exactly 8 choices")
    configuration = value.get("configuration")
    if configuration not in CONFIG_COMPONENTS:
        raise ValueError(f"unsupported configuration: {configuration!r}")
    components = value.get("components")
    expected = CONFIG_COMPONENTS[configuration]
    if not isinstance(components, list) or len(components) != expected:
        raise ValueError(f"{configuration} requires {expected} non-mesh components")
    clean_components = [_clean_component(item) for item in components]

    mesh = _clean_rule(value.get("mesh"), ("Number", "Position"))
    if mesh["name"] == "Constant":
        raise ValueError("the mesh must be governed by a non-constant rule")

    distractors = value.get("distractors")
    if not isinstance(distractors, list) or len(distractors) != 3:
        raise ValueError("exactly three distractor attributes are required for 8 choices")
    clean_distractors: list[str] = []
    valid_components = {str(index) for index in range(expected)} | {"mesh"}
    for item in distractors:
        if not isinstance(item, str) or item.count(".") != 1:
            raise ValueError("distractors use '<component>.Attribute', e.g. 'mesh.Number'")
        owner, attribute = item.split(".")
        if owner not in valid_components or attribute not in ATTRIBUTES:
            raise ValueError(f"invalid distractor attribute: {item!r}")
        if owner == "mesh" and attribute not in {"Number", "Position"}:
            raise ValueError("mesh distractors may change only Number or Position")
        clean_distractors.append(f"{owner}.{attribute}")
    if len(set(clean_distractors)) != 3:
        raise ValueError("distractor attributes must be distinct")
    if not any(item.startswith("mesh.") for item in clean_distractors):
        raise ValueError("at least one distractor must modify the mesh")

    return {
        "configuration": configuration,
        "components": clean_components,
        "mesh": mesh,
        "distractors": clean_distractors,
        "choices": 8,
    }


def rule_family(spec: dict[str, Any]) -> dict[str, Any]:
    """Return a value-independent family signature for balancing."""
    return {
        "configuration": spec["configuration"],
        "components": [
            {key: {"name": rule["name"], "attribute": rule["attribute"]} for key, rule in component.items()}
            for component in spec["components"]
        ],
        "mesh": {"name": spec["mesh"]["name"], "attribute": spec["mesh"]["attribute"]},
        "distractors": sorted(spec["distractors"]),
    }
