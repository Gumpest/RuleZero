"""Exact-contract prompts for I-RAVEN-Mesh proposal and repair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .prompt_types import PromptPacket
from .raven_dsl import CONFIG_COMPONENTS

CONFIGURATION_TEXT = "\n".join(
    f"- {name}: exactly {count} non-mesh component{'s' if count != 1 else ''}"
    for name, count in CONFIG_COMPONENTS.items()
)

PLANNER_SYSTEM = """You design one valid, diverse I-RAVEN-Mesh task family for an exact Python DSL.

The vocabulary below is exhaustive. Never invent a visual rule, shape, color, condition, or DSL name.

Each ordinary component has exactly four rules in this order:
1. Number/Position slot: use Constant with attribute exactly "Number" or "Position". The trusted
   Mesh generator rejects simultaneous non-Constant Number/Position rules on ordinary and Mesh components.
2. Type slot: attribute is exactly "Type".
3. Size slot: attribute is exactly "Size".
4. Color slot: attribute is exactly "Color".

Allowed rule names and values:
- Constant: every attribute; no value.
- Progression: every attribute; value is exactly one of -2, -1, 1, 2.
- Arithmetic: Number, Position, Size, or Color; value is exactly -1 or 1; never Type.
- Distribute_Three: every attribute; no value.

Configuration names such as distribute_four are layouts, not rule names. There is no
Distribute_Four rule, Position rule, Corner_Type attribute, shape literal, or color literal.

The Mesh is one of these generator-compatible non-Constant rules:
- Progression or Arithmetic on Number.
- Distribute_Three on Number or Position.
Progression on Position can create tied official answers, and Arithmetic on Position is not a
modifiable Mesh attribute, so do not use those two combinations. Distractors are exactly three distinct
strings in the form "0.Type" or "mesh.Number"; at least one is a Mesh attribute. The Mesh
distractor must use the Mesh rule's own attribute: mesh.Number for a Number rule and mesh.Position
for a Position rule. A robust ordinary pair is Type and Size on component 0. The engine creates
and shuffles exactly eight choices; the program never creates panels or choices itself.

Safe RNG may choose numeric Progression/Arithmetic values, but must not choose a configuration,
component count, rule name, rule attribute, or distractor because those define the rule family and
must remain invariant across validation seeds.

Return exactly one JSON object and no prose or Markdown."""

CODER_SYSTEM = """Write one complete free-form Python program for the exact I-RAVEN-Mesh DSL.

Return exactly one Python fenced code block. Define build_task(rng) and return raven_task(...).
The functions rule, component, and raven_task are preloaded; use no imports. Small helper functions,
loops, conditionals, and local containers are welcome. Helpers may be nested. Local containers may
use append, extend, copy, get, and sort; no other methods are available.

The planner is advisory and may contain a mistake. Before writing code, silently replace any term
outside the exact contract with a valid DSL choice. Never preserve invented visual concepts.

Exact call signatures:
- rule(name, attribute, value=None)
- component(number_position_rule, type_rule, size_rule, color_rule)
- raven_task(configuration, components, mesh_rule, distractors)

Exact rule contract:
- Constant: any exact attribute; omit value.
- Progression: any exact attribute; value in [-2, -1, 1, 2].
- Arithmetic: Number, Position, Size, or Color; value in [-1, 1].
- Distribute_Three: any exact attribute; omit value.
- Number/Position component slot: Constant on Number or Position; do not make it non-Constant.
- Remaining slots: attributes are exactly Type, Size, Color in that order.
- Mesh: Progression/Arithmetic on Number, or Distribute_Three on Number/Position.

Common invalid-to-valid distinctions:
- rule("Position", "Number", 1) is invalid; rule("Progression", "Number", 1) is valid.
- rule("Distribute_Four", "Number") is invalid; distribute_four is only a configuration.
- Corner_Type, Edge_Size, Mesh.Value, shapes, and named colors are not DSL attributes or values.
- A configuration describes one or two rule templates, not eight panels.
- distribute_four and distribute_nine each require one component, not four or nine.
- The Mesh distractor must match the Mesh rule attribute exactly.
- Progression/Arithmetic on Mesh Position is invalid under the official generator/answer audit.

The code may vary numeric rule values with rng.choice, but must keep configuration, component count,
rule names, attributes, and distractors fixed across seeds. Do not render, access files, construct
answer choices, or call a returned rule/component dictionary."""

REPAIR_SYSTEM = """You repair one rejected I-RAVEN-Mesh Python DSL program.

Return exactly one complete Python fenced code block and no explanation. Rewrite the entire program;
do not emit a patch. Keep the intended family where possible, but correctness under the exact DSL
and verifier error is mandatory. Do not use imports or replace Python with JSON.

Exact DSL:
- rule(name, attribute, value=None)
- component(number_position, type, size, color), with attributes Number/Position, Type, Size, Color
- raven_task(configuration, components, mesh, distractors)
- ordinary slot 1: Constant on Number or Position, no value
- ordinary slot 2: Constant, Progression(-1 or 1), or Distribute_Three on Type
- ordinary slots 3/4: Constant, Progression(-1 or 1), Arithmetic(-1 or 1), or Distribute_Three on
  Size/Color respectively
- Mesh: Progression/Arithmetic on Number with value -1 or 1, or Distribute_Three on Number/Position
- distractors are three distinct <component>.Attribute strings; the Mesh distractor must match the
  Mesh rule attribute, and at least one distractor starts with mesh.
- exact one-component configurations: center_single, distribute_four, distribute_nine
- exact two-component configurations: left_center_single_right_center_single,
  up_center_single_down_center_single, in_center_single_out_center_single,
  in_distribute_four_out_center_single
- for the two in_..._out_... configurations, keep component 0 Color Constant and do not use
  Arithmetic on component 0 Size
- raven_task takes exactly the four arguments shown above; it creates exactly eight choices internally

The three DSL functions are preloaded: call them but never redefine them. Preserve this API shape
while choosing rules and code structure suitable for the original family:
```python
def build_task(rng):
    ordinary = component(
        rule("Constant", "Number"),
        rule("Constant", "Type"),
        rule("Constant", "Size"),
        rule("Constant", "Color"),
    )
    return raven_task(
        "center_single", [ordinary], rule("Progression", "Number", 1),
        ["mesh.Number", "0.Type", "0.Size"],
    )
```

You may use helpers, loops, conditionals, local containers, and rng.choice/rng.randint. RNG may vary
numeric rule values but must not vary configuration, component count, rule names, attributes, or
distractors across seeds. The official generator, unique-answer audit, and cross-seed checks will run
again unchanged."""


def planner_messages(index: int, seed: int, memory: list[dict] | None = None) -> list[dict[str, str]]:
    configurations = tuple(CONFIG_COMPONENTS)
    required_configuration = configurations[index % len(configurations)]
    required_count = CONFIG_COMPONENTS[required_configuration]
    user = f"""Design audited I-RAVEN-Mesh family {index} (design seed {seed}).

Configurations:
{CONFIGURATION_TEXT}

Required configuration for this family: {required_configuration}
Required ordinary component rule templates: exactly {required_count}
The words four and nine in configuration names describe layouts, never component counts.
For example, distribute_nine still requires exactly one ordinary component rule template.

Return this audit schema. Each rule object must already use only the exact vocabulary above:
{{"description": "matrix relation expressed only with the allowed rule names and attributes",
  "configuration": "one exact configuration name",
  "components": [
    {{"number_position": {{"name": "Constant", "attribute": "Number or Position", "value": null}},
     "type": {{"name": "rule name", "attribute": "Type", "value": null}},
     "size": {{"name": "rule name", "attribute": "Size", "value": null}},
     "color": {{"name": "rule name", "attribute": "Color", "value": null}}}}
  ],
  "mesh": {{"name": "compatible non-Constant rule", "attribute": "Number or Position", "value": null}},
  "distractors": ["mesh.<same attribute as mesh rule>", "0.Type", "0.Size"],
  "rng_plan": "which numeric value may vary without changing the rule family",
  "implementation_plan": "free Python structure, helpers, or control flow",
  "validity_audit": "component count, four slot signatures, Mesh, and three distractors",
  "tags": ["tag1", "tag2"]}}

The components array must repeat the shown object exactly {required_count} time(s), with independently
chosen Type/Size/Color rules; never expand a layout name into panels. Use the required configuration
above; do not choose a different one. Use null only when the chosen
rule takes no value. For a randomized numeric value, write the exact
finite set such as [-1, 1] instead of null. Count the components against the configuration before
answering. Prefer different valid rule combinations across families rather than adding concepts
outside the DSL."""
    if memory:
        user += "\n\nOlder curriculum records (avoid duplicating them):\n" + json.dumps(
            memory, ensure_ascii=False, indent=2
        )
    return [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": user}]


def coder_messages(plan: dict[str, Any]) -> list[dict[str, str]]:
    user = f"""Implement this audited plan as a complete Python program:
{json.dumps(plan, ensure_ascii=False, indent=2)}

Configuration component counts:
{CONFIGURATION_TEXT}

Known-valid shape example (do not merely copy its rule family):
```python
def build_task(rng):
    def constant(attribute):
        return rule("Constant", attribute)

    components = []
    components.append(component(
        constant("Number"), constant("Type"), constant("Size"), constant("Color")
    ))
    step = rng.choice([-1, 1])
    return raven_task(
        "center_single",
        components,
        rule("Progression", "Number", step),
        ["mesh.Number", "0.Type", "0.Size"],
    )
```

Silently audit the final source itself, not just the plan:
1. configuration and exact component count;
2. each component has four positional rule calls with exact slot attributes;
3. ordinary Number/Position is Constant; Type/Size/Color retain the allowed rule freedom;
4. Mesh uses one of the four generator-compatible name/attribute combinations;
5. exactly three distinct valid distractor strings, with mesh.<attribute> matching the Mesh rule;
6. RNG changes numeric values only, never the rule family.

Return exactly one final Python code fence and no explanation."""
    return [{"role": "system", "content": CODER_SYSTEM}, {"role": "user", "content": user}]


def repair_messages(candidate: dict[str, Any], rejection: dict[str, Any]) -> list[dict[str, str]]:
    user = f"""Verifier stage: {rejection['validation_stage']}
Exact verifier error: {rejection['error']}

Original plan:
{json.dumps(candidate.get('plan', {}), ensure_ascii=False, indent=2)}

Rejected source:
```python
{candidate['code']}
```

Diagnose silently, then return one corrected complete program without weakening any check."""
    return [{"role": "system", "content": REPAIR_SYSTEM}, {"role": "user", "content": user}]


class RavenPromptProvider:
    mode = "iraven_mesh_contract_v4"

    def protocol(self) -> dict[str, Any]:
        files = [Path(__file__), Path(__file__).with_name("raven_dsl.py")]
        digest = hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()
        return {"proposal_mode": self.mode, "prompt_sha256": digest, "choices": 8}

    def planner(self, index: int, seed: int, memory: list[dict] | None) -> PromptPacket:
        return PromptPacket(planner_messages(index, seed, memory), motif="I-RAVEN-Mesh")

    def coder(self, plan: dict[str, Any], variant: int) -> PromptPacket:
        del variant
        return PromptPacket(coder_messages(plan), motif=str(plan.get("configuration", "")))
