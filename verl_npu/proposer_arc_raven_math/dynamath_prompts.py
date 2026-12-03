"""Auditable constrained-choice prompts for DynaMath V3.

The trusted DynaMath DSL has five semantic axes: ``topic``, ``rule``,
``multiplier``, ``offset``, and ``value_band``.  V3 locks the macro topic and
value band for coverage while the Coder owns the other three axes inside
deterministic, balanced choice menus.  Rendering style is scheduled
independently and is not counted as semantic freedom.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import dynamath_dsl
from .dynamath_dsl import (
    LAYOUTS,
    MULTIPLIERS,
    PALETTES,
    TOPIC_RULES,
    VALUE_BANDS,
)
from .prompt_types import PromptPacket


FAMILIES = tuple((topic, rule) for topic, rules in TOPIC_RULES.items() for rule in rules)
OFFSETS = tuple(range(-12, 13))
STYLE_SLOTS = tuple((palette, layout) for palette in PALETTES for layout in LAYOUTS)
SEMANTIC_AXES = ("topic", "rule", "multiplier", "offset", "value_band")
LOCKED_SEMANTIC_AXES = ("topic", "value_band")
FREE_SEMANTIC_AXES = ("rule", "multiplier", "offset")
FREEDOM_SCORE = f"{len(FREE_SEMANTIC_AXES)}/{len(SEMANTIC_AXES)}"

# Alternating signs ensures that every three-value multiplier menu contains
# both positive and negative transformations.  Rotating the menu order keeps
# a persistent "pick the first value" policy visible to the entropy audit.
MULTIPLIER_ORDER = (-3, 1, -2, 2, -1, 3)
MULTIPLIER_MENU_SIZE = 3
OFFSET_MENU_SIZE = 5
OFFSET_MENU_STEP = 7


def _base_seed(index: int, seed: int) -> int:
    """Recover the run seed when the pipeline passes ``run_seed + index``."""

    return seed - index


def _rotate(values: tuple[Any, ...], start: int) -> tuple[Any, ...]:
    start %= len(values)
    return values[start:] + values[:start]


def design_envelope(index: int, seed: int) -> dict[str, Any]:
    """Return the reproducible V3 choice envelope for one proposal condition."""

    base = _base_seed(index, seed)
    # Seven is coprime to eleven, so anchor rules remain balanced in every
    # reasonably sized prefix while topics retain their natural 4/4/3 weight.
    family_index = (base + index * 7) % len(FAMILIES)
    topic, anchor_rule = FAMILIES[family_index]
    topic_rules = tuple(TOPIC_RULES[topic])
    rule_options = _rotate(topic_rules, topic_rules.index(anchor_rule))

    multiplier_start = (base + index * 5) % len(MULTIPLIER_ORDER)
    multiplier_options = _rotate(MULTIPLIER_ORDER, multiplier_start)[:MULTIPLIER_MENU_SIZE]

    offset_start = (base + index * 11) % len(OFFSETS)
    offset_options = tuple(
        OFFSETS[(offset_start + position * OFFSET_MENU_STEP) % len(OFFSETS)]
        for position in range(OFFSET_MENU_SIZE)
    )

    value_band = tuple(VALUE_BANDS)[(base + index * 2) % len(VALUE_BANDS)]
    palette, layout = STYLE_SLOTS[(base + index * 5) % len(STYLE_SLOTS)]
    return {
        "slot_id": index,
        "freedom_score": FREEDOM_SCORE,
        "locked": {
            "topic": topic,
            "value_band": value_band,
            "palette": palette,
            "layout": layout,
        },
        "choices": {
            "rule": list(rule_options),
            "multiplier": list(multiplier_options),
            "offset": list(offset_options),
        },
        # Internal coverage bookkeeping; intentionally omitted from the public
        # Planner prompt so it cannot become a recommendation to the Coder.
        "coverage_anchor_rule": anchor_rule,
    }


def plan_contract_error(plan: dict[str, Any], envelope: dict[str, Any]) -> str | None:
    """Return why a Planner output changed its scheduled public envelope."""

    expected = {
        "slot_id": envelope["slot_id"],
        "freedom_score": envelope["freedom_score"],
        "locked": envelope["locked"],
        "choices": envelope["choices"],
    }
    for field, value in expected.items():
        if plan.get(field) != value:
            return f"plan field {field} does not preserve the scheduled envelope"
    return None


def contract_error(spec: dict[str, Any], envelope: dict[str, Any]) -> str | None:
    """Return why a normalized spec violates its scheduled V3 envelope."""

    locked = envelope["locked"]
    choices = envelope["choices"]
    for field in ("topic", "value_band", "palette", "layout"):
        if spec.get(field) != locked[field]:
            return f"locked field {field}={spec.get(field)!r}, expected {locked[field]!r}"
    for field in FREE_SEMANTIC_AXES:
        if spec.get(field) not in choices[field]:
            return f"free field {field}={spec.get(field)!r} is outside {choices[field]!r}"
    return None


def choice_ranks(spec: dict[str, Any], envelope: dict[str, Any]) -> dict[str, int]:
    """Locate each Coder-owned value in its menu for collapse diagnostics."""

    return {
        field: list(envelope["choices"][field]).index(spec[field])
        for field in FREE_SEMANTIC_AXES
    }


CONTRACT = "\n".join(
    f"- {topic}: {', '.join(rules)}" for topic, rules in TOPIC_RULES.items()
)

PLANNER_SYSTEM = f"""You are the Planner for an exact dynamic visual-mathematics benchmark.

The trusted renderer draws three demonstrations plus one query and computes exact integer answers using:
answer = multiplier * trusted_visual_metric(rule) + offset.

This V3 protocol intentionally gives the Coder exactly 3/5 semantic freedom. The scheduler locks topic and
value_band. The Coder, not you, must make the final rule, multiplier, and offset choices from the supplied
menus. Palette and layout are fixed nuisance controls and do not count toward semantic freedom.

Exact topic/rule vocabulary:
{CONTRACT}

Return exactly one JSON object with no Markdown or prose outside it. Preserve the public envelope verbatim.
Menu order is deliberately rotated and conveys no preference. Do not collapse a menu to one preferred value
and do not claim that any one choice is already final. Explain how every allowed choice remains exact,
nondegenerate, demonstration-dependent, and suitable for difficulty filtering. Never add query answers or
concrete sampled scene values."""

CODER_SYSTEM = f"""You are the autonomous Coder for the exact DynaMath DSL.

You own exactly three of five semantic axes: rule, multiplier, and offset. Choose one value for each from the
Planner's supplied menus. Keep the locked topic and value_band verbatim. Also keep the scheduled palette and
layout verbatim. Choose a coherent nontrivial combination that requires demonstrations to infer the affine
mapping. Menu positions are exchangeable: the first item is not an anchor, default, or recommendation. Make
three independent choices from the full menus rather than repeatedly favoring the first item or familiar
values such as multiplier +/-2. Do not mechanically copy a prose recommendation.

Return exactly one complete Python fenced code block. Define build_task(rng) and return math_task(...).
math_task is preloaded. Use no imports, do not render images, do not compute or return answers, and keep the
resulting seven-field family invariant across RNG seeds.

Hard sandbox syntax contract:
- The first executable line must be exactly ``def build_task(rng):``.
- ``build_task`` must be the only top-level definition and must return the DSL result.
- Never use imports, decorators, annotations, lambdas, recursion, attribute calls, indirect calls, or extra
  DSL fields.
- Runtime RNG may only affect implementation-neutral control flow; it must never change the seven fields.

Available call:
math_task(topic, rule, multiplier=1, offset=0, value_band="medium", palette="blue", layout="plain")

Exact topic/rule vocabulary:
{CONTRACT}
Multiplier must be one of {list(MULTIPLIERS)}; offset must be an integer in [-12, 12]; value_band must be one
of {list(VALUE_BANDS)}; palette must be one of {list(PALETTES)}; layout must be one of {list(LAYOUTS)}.
Return only the final code fence."""


def planner_messages(index: int, seed: int, memory: list[dict] | None = None) -> list[dict[str, str]]:
    envelope = design_envelope(index, seed)
    public_envelope = {
        key: envelope[key] for key in ("slot_id", "freedom_score", "locked", "choices")
    }
    user = f"""Design constrained-choice slot {index} (design seed {seed}).

Mandatory V3 envelope (preserve every value and every menu item verbatim):
{json.dumps(public_envelope, ensure_ascii=False, indent=2)}

Return exactly this schema:
{{"description": "what the locked visual domain measures and why demonstrations reveal an affine rule",
  "slot_id": {index},
  "freedom_score": "{FREEDOM_SCORE}",
  "locked": {json.dumps(envelope['locked'], ensure_ascii=False)},
  "choices": {json.dumps(envelope['choices'], ensure_ascii=False)},
  "choice_tradeoffs": "compare the allowed rules and affine choices without selecting final values",
  "validity_audit": "why every menu combination remains exact and nondegenerate",
  "difficulty_rationale": "what reasoning is required before Solver filtering",
  "tags": ["visual-math", "rule-transfer", "freedom-3-of-5"]}}

The Coder must retain real ownership of rule, multiplier, and offset. Do not replace the choices with exact
final fields."""
    if memory:
        user += "\n\nPrior scored examples are qualitative calibration only:\n" + json.dumps(
            memory, ensure_ascii=False, indent=2
        )
    return [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": user}]


def coder_messages(plan: dict[str, Any]) -> list[dict[str, str]]:
    user = f"""Implement this constrained-choice plan:
{json.dumps(plan, ensure_ascii=False, indent=2)}

Independently choose one allowed rule, multiplier, and offset. Use all four locked values verbatim. The final
program must be complete, deterministic across runtime seeds, and contain exactly one math_task result.
Return only one Python code fence."""
    return [{"role": "system", "content": CODER_SYSTEM}, {"role": "user", "content": user}]


def repair_messages(candidate: dict[str, Any], rejection: dict[str, Any]) -> list[dict[str, str]]:
    del candidate, rejection
    raise RuntimeError(
        "DynaMath V3 disables feedback repair because a rewrite can change the audited semantic envelope"
    )


class DynaMathPromptProvider:
    mode = "dynamath_constrained_choice_v3"

    def protocol(self) -> dict[str, Any]:
        source = Path(__file__)
        dsl = Path(dynamath_dsl.__file__).resolve()
        audit = source.with_name("dynamath_pipeline.py")
        return {
            "proposal_mode": self.mode,
            "prompt_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "dsl_sha256": hashlib.sha256(dsl.read_bytes()).hexdigest(),
            "contract_audit_sha256": hashlib.sha256(audit.read_bytes()).hexdigest(),
            "semantic_axes": list(SEMANTIC_AXES),
            "locked_semantic_axes": list(LOCKED_SEMANTIC_AXES),
            "free_semantic_axes": list(FREE_SEMANTIC_AXES),
            "freedom_score": FREEDOM_SCORE,
            "multiplier_menu_size": MULTIPLIER_MENU_SIZE,
            "offset_menu_size": OFFSET_MENU_SIZE,
            "families": len(FAMILIES),
        }

    def planner(self, index: int, seed: int, memory: list[dict] | None) -> PromptPacket:
        envelope = design_envelope(index, seed)
        motif = f"{envelope['locked']['topic']}/{envelope['coverage_anchor_rule']}/v3"
        return PromptPacket(planner_messages(index, seed, memory), motif=motif)

    def coder(self, plan: dict[str, Any], variant: int) -> PromptPacket:
        locked = plan.get("locked", {})
        motif = f"{locked.get('topic', '')}/constrained-choice/v3"
        return PromptPacket(
            coder_messages(plan),
            motif=motif,
            concept_lens=f"coder-choice-{variant}",
        )
