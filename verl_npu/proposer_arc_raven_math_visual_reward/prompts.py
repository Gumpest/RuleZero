"""BARC-inspired task-planning and program-synthesis prompts."""

from __future__ import annotations

import json
import re
from typing import Any

FAMILIES = (
    "connected-component selection and transformation",
    "movement or gravity using obstacles and spatial relations",
    "symmetry completion or reflection",
    "cropping, extraction, or bounding-box composition",
    "repetition, tiling, scaling, or pattern continuation",
    "enclosure, holes, borders, or inside/outside relations",
    "counting, rays, alignment, or intersection",
    "conditional recoloring based on shape and context",
)

PLANNER_SYSTEM = """You design one diverse, solvable ARC task that will be implemented by a sandboxed Python code generator.

Design a rule only when all of these hard requirements can be guaranteed by construction:
- The input and output are rectangular integer grids. Input dimensions are at most 20x20, output dimensions are at most 30x30, and every cell color is in 0..9. Grid dimensions are never color values.
- The target and every transformation parameter are uniquely recoverable from the input alone. There are no ties, hidden state, generation history, or ambiguous distractors.
- Every generated example changes at least one cell or changes the grid dimensions. The proof must use a construction invariant, not probability.
- Every output contains at least two colors, so the task does not collapse to a blank, single-pixel, or single-color answer.
- Coordinate ranges are non-empty for the smallest allowed grid. Every movement, reflection, rotation, crop, ray, and expansion is guaranteed to stay in bounds or has an explicit deterministic boundary rule.
- The generator can construct a valid example directly. It must not depend on lucky random placement, unbounded retries, recursion, or a fallback that raises, passes, or returns a partially valid grid.
- The implementation contract is exactly `generate_input()` with no arguments and `main(input_grid)`. The design seed in the request is for planning diversity only; generated code cannot read or derive values from it.
- Before each call to `generate_input()`, the harness seeds the already available global `random` and `np.random` modules. The generator must use that global seeded randomness directly. It must never call `random.seed` or `np.random.seed`, create `random.Random`, inspect RNG state, use a global counter, or hard-code a seed-to-example schedule.
- The construction must genuinely sample at least three meaningful attributes such as size, position, color, shape, or distractors. Give each sampled attribute a concrete valid domain and use enough combinations that 8 differently seeded calls are expected to yield at least 6 distinct inputs and at least 2 distinct outputs. At least one sampled attribute must affect the output, not only irrelevant distractors.
- The rule has a short, robust implementation using integer grid operations. Avoid arbitrary-centroid geometry and other numerically fragile operations unless integer closure and bounds are proved.

Reject and redesign any proposal that merely says an error is unlikely, rare, or avoided by randomness. In particular, never use color 10, never use a grid dimension as a color, never claim that (c + 10) modulo 10 changes c, and never extract a target that is guaranteed to make every output single-color.

Return exactly one JSON object and no prose, Markdown, or code fence."""

CODER_SYSTEM = """You implement one ARC generator from the supplied plan.

Return exactly one complete Python fenced code block and no other text. Use no imports anywhere: `np` and `random` are already available. Define `generate_input()` and `main(input_grid)`, plus small helper functions when useful.

Implement the plan's visual rule and guarantees completely. Treat `implementation_sketch` as untrusted pseudocode: if it conflicts with the description, contains an invalid range, fixed seed, `pass`, TODO, or unfinished correction, silently replace that detail with a correct implementation. Never output drafts, alternatives, test code, or self-correction commentary. Prefer clear complete code over clever or excessively short code."""


def planner_messages(index: int, seed: int, memory: list[dict] | None = None) -> list[dict[str, str]]:
    family = FAMILIES[index % len(FAMILIES)]
    user = f"""Design task family {index} (design seed {seed}).
Primary motif: {family}.

First silently audit the design against every hard requirement in the system message. If any guarantee is only probabilistic or cannot be stated precisely, revise the design before answering. Prefer a simple guaranteed construction over a complicated fragile one.

Use this exact JSON schema:
{{"description": "precise transformation and target-selection rule",
  "input_construction": "step-by-step direct construction with valid coordinate ranges and a deterministic valid fallback if one is needed",
  "observable_cue": "how main uniquely infers the target and every parameter from input_grid",
  "target_uniqueness_proof": "construction invariant that rules out every tie or competing target",
  "non_identity_guarantee": "specific input cells or dimensions that must differ after the transformation",
  "bounds_proof": "why every generated coordinate and transformed coordinate remains valid",
  "palette": [0, 1, 2],
  "output_non_degeneracy": "why every output has at least two colors",
  "diversity_plan": "three or more concrete random variables, their valid sampling domains, and how they change both inputs and outputs; use global random directly, never a seed argument or fixed schedule",
  "implementation_sketch": "a short integer-grid algorithm explicitly named generate_input() with no arguments and main(input_grid); no Python source",
  "tags": ["tag1", "tag2"]}}

The palette shown above is only a schema example: replace it with the complete set of numeric colors your task may emit, all within 0..9. In input_construction and diversity_plan, say exactly which values are sampled by calls such as random.choice or random.randint; do not refer to a seed variable. Ensure the description, construction, and every proof agree exactly."""
    if memory:
        user += (
            "\nHistorical curriculum feedback (measured with the listed older model):\n"
            + json.dumps(memory, ensure_ascii=False)
            + "\nDesign a different rule or a new composition. Do not copy these tasks. Re-audit the new design against the full contract."
        )
    return [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": user}]


def coder_messages(plan: dict[str, Any], variant: int) -> list[dict[str, str]]:
    plan_text = json.dumps(plan, ensure_ascii=False)
    user = f'''Implement variant {variant} of this ARC design:
{plan_text}

Contract:
- Define `generate_input()` with no arguments. The harness externally seeds the preloaded global `random` and `np.random` before each call. Use them directly; never call a seed function, instantiate a private RNG, or use mutable global state.
- Construct one guaranteed unique target explicitly. Do not rely on random noise or lucky placement to create or distinguish it.
- Choose object sizes first, derive a sufficiently large grid, then sample only from coordinate ranges that are non-empty for every possible choice. Prefer direct placement in disjoint regions. Any bounded retry must have a deterministic fallback that constructs a complete valid input.
- `main(input_grid)` has no random calls. It receives a plain `list[list[int]]`; first convert it with `grid = np.array(input_grid, dtype=int)`. Infer every target and parameter from the grid rather than generation variables.
- Before changing a grid, find the complete target and validate every source and destination coordinate. Use iterative component search rather than recursion. Assign every local variable on every path.
- Use no import, class, async, decorator, global, nonlocal, dunder name, private attribute, I/O, reflection, or dynamic code. At module level use only functions and literal constants. Do not include a main guard.
- Return rectangular integer grids with colors 0..9 and dimensions no larger than 30x30. Every generated input must change, and every output must retain at least two colors.
- Across 8 externally seeded calls, produce at least 6 distinct inputs. Among the first 4 visible examples, at least 3 outputs must be distinct. Randomize size, position, color, shape, or distractors, including an attribute that changes the output.

Before returning, silently inspect the final code itself: it must parse completely, contain both required functions, contain no imports or unfinished branches, use only defined variables, have non-empty random ranges and in-bounds indexing, and satisfy deterministic replay, non-identity, and diversity. Fix any issue found. Do not print the inspection.

Return exactly:
```python
# complete final source only
```'''
    return [{"role": "system", "content": CODER_SYSTEM}, {"role": "user", "content": user}]


def _json_objects(text: str):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            yield value


def _final_answer(text: str) -> str:
    return text.rsplit("</think>", 1)[-1]


def _strip_preloaded_imports(code: str) -> str:
    allowed = {"import random", "import numpy as np"}
    return "".join(
        line
        for line in code.splitlines(keepends=True)
        if not (line == line.lstrip() and line.split("#", 1)[0].strip() in allowed)
    ).strip()


def parse_plan(text: str) -> dict[str, Any]:
    for value in _json_objects(_final_answer(text)):
        if isinstance(value.get("description"), str) and value["description"].strip():
            return value
    raise ValueError("planner response contains no valid plan JSON")


def parse_candidate(text: str) -> tuple[str, str]:
    text = _final_answer(text)
    for value in _json_objects(text):
        code = value.get("code")
        if isinstance(code, str) and code.strip():
            description = value.get("description", "")
            return str(description).strip(), _strip_preloaded_imports(code)
    fenced = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return "", _strip_preloaded_imports(fenced.group(1))
    raise ValueError("coder response contains neither code JSON nor a Python fence")
