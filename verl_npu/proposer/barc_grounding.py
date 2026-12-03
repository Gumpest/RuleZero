"""Prompt providers for native and hand-written-BARC-grounded proposals."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .prompts import CODER_SYSTEM, FAMILIES, PLANNER_SYSTEM, coder_messages, planner_messages


DEFAULT_BARC_ROOT = Path(__file__).resolve().parents[2] / "utils/datazoo/BARC"
EXPECTED_HANDWRITTEN_SEEDS = 162
SEED_PATTERN = re.compile(r"^[0-9a-f]{8}(?:_[A-Za-z]+)?\.py$")
TOKEN_PATTERN = re.compile(r"[a-z][a-z0-9_-]{1,}")
PROMPT_CUTOFF = "# ============= remove below this point for prompting ============="

CONCEPT_LENSES = (
    "AboveBelow",
    "Center",
    "CleanUp",
    "CompleteShape",
    "Copy",
    "Count",
    "ExtendToBoundary",
    "ExtractObjects",
    "FilledNotFilled",
    "HorizontalVertical",
    "InsideOutside",
    "MoveToBoundary",
    "Order",
    "SameDifferent",
    "TopBottom2D",
    "TopBottom3D",
)

# These helpers import SciPy directly or depend on helpers that do. They are
# useful conceptual references, but not valid examples for the proposer worker.
UNAVAILABLE_HELPERS = frozenset(
    {
        "detect_objects",
        "find_connected_components",
        "generate_sprite",
        "is_contiguous",
        "object_boundary",
        "object_neighbors",
        "random_free_location_for_object",
        "random_free_location_for_sprite",
        "random_sprite",
    }
)


def _source_hash(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _tokens(text: str) -> set[str]:
    return set(TOKEN_PATTERN.findall(text.lower().replace("_", " ")))


def _comment_block(lines: list[str], marker: str) -> list[str]:
    start = next((index for index, line in enumerate(lines) if line.strip().lower() == marker), None)
    if start is None:
        return []
    values: list[str] = []
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if stripped.lower() in {"# concepts:", "# description:"}:
            break
        if stripped.startswith(("def ", "class ")):
            break
        if stripped.startswith("#"):
            value = stripped[1:].strip()
            if value:
                values.append(value)
        elif stripped:
            break
    return values


def _helper_calls(source: str) -> tuple[str, ...]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ()
    locally_defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    ignored = {
        "abs", "all", "any", "dict", "enumerate", "filter", "float", "int",
        "isinstance", "len", "list", "map", "max", "min", "next", "pow",
        "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
        "main", "generate_input",
    }
    calls = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    return tuple(sorted(calls - locally_defined - ignored))


class _PromptSanitizer(ast.NodeTransformer):
    def visit_Import(self, node: ast.Import):  # noqa: N802
        return None

    def visit_ImportFrom(self, node: ast.ImportFrom):  # noqa: N802
        return None

    def visit_FunctionDef(self, node: ast.FunctionDef):  # noqa: N802
        node = self.generic_visit(node)
        node.returns = None
        arguments = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        for argument in arguments:
            argument.annotation = None
        if node.args.vararg:
            node.args.vararg.annotation = None
        if node.args.kwarg:
            node.args.kwarg.annotation = None
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign):  # noqa: N802
        node = self.generic_visit(node)
        if node.value is None:
            return None
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)


def _sanitized_source(source: str) -> str:
    source = source.split(PROMPT_CUTOFF, 1)[0].strip()
    try:
        tree = _PromptSanitizer().visit(ast.parse(source))
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)
    except SyntaxError:
        return "\n".join(
            line for line in source.splitlines()
            if not line.lstrip().startswith(("import ", "from "))
        ).strip()


@dataclass(frozen=True)
class SeedRecord:
    seed_id: str
    path: Path
    concepts: tuple[str, ...]
    description: str
    source: str
    helper_calls: tuple[str, ...]

    @property
    def retrieval_text(self) -> str:
        return " ".join((*self.concepts, self.description, *self.helper_calls))

    def abstract_card(self) -> dict[str, object]:
        return {
            "seed_id": self.seed_id,
            "concepts": list(self.concepts[:8]),
            "description": self.description[:480],
        }


def _parse_seed(path: Path) -> SeedRecord:
    raw = path.read_text(encoding="utf-8")
    prompt_source = raw.split(PROMPT_CUTOFF, 1)[0].strip()
    lines = prompt_source.splitlines()
    concepts = tuple(
        part.strip()
        for line in _comment_block(lines, "# concepts:")
        for part in line.split(",")
        if part.strip()
    )
    return SeedRecord(
        seed_id=path.stem,
        path=path,
        concepts=concepts,
        description=" ".join(_comment_block(lines, "# description:")).strip(),
        source=_sanitized_source(prompt_source),
        helper_calls=_helper_calls(prompt_source),
    )


class SeedCatalog:
    """Deterministic lexical retrieval over BARC's hand-written seeds only."""

    def __init__(self, records: Iterable[SeedRecord]) -> None:
        self.records = tuple(sorted(records, key=lambda item: item.seed_id))
        if not self.records:
            raise ValueError("BARC hand-written seed catalog is empty")
        self._token_sets = {record.seed_id: _tokens(record.retrieval_text) for record in self.records}
        frequency = Counter(token for tokens in self._token_sets.values() for token in tokens)
        count = len(self.records)
        self._idf = {
            token: math.log((count + 1) / (occurrences + 1)) + 1.0
            for token, occurrences in frequency.items()
        }

    @classmethod
    def from_barc(cls, barc_root: Path) -> "SeedCatalog":
        seed_dir = (Path(barc_root) / "seeds").resolve()
        if not seed_dir.is_dir():
            raise FileNotFoundError(f"BARC hand-written seed directory not found: {seed_dir}")
        paths = sorted(
            path for path in seed_dir.iterdir()
            if path.is_file() and SEED_PATTERN.fullmatch(path.name)
        )
        return cls(_parse_seed(path) for path in paths)

    @property
    def source_sha256(self) -> str:
        return _source_hash(record.path for record in self.records)

    def retrieve(
        self,
        query: str,
        *,
        limit: int,
        salt: int,
        exclude_helpers: frozenset[str] = frozenset(),
    ) -> list[SeedRecord]:
        if limit <= 0:
            return []
        query_tokens = _tokens(query)
        relevance = {}
        for record in self.records:
            document = self._token_sets[record.seed_id]
            overlap = query_tokens & document
            relevance[record.seed_id] = (
                sum(self._idf.get(token, 1.0) for token in overlap)
                / math.sqrt(max(len(document), 1))
                if overlap else 0.0
            )
        selected: list[SeedRecord] = []
        remaining = [
            record for record in self.records
            if not (set(record.helper_calls) & exclude_helpers)
        ]
        while remaining and len(selected) < limit:
            def rank(record: SeedRecord) -> tuple[float, str]:
                penalty = 0.0
                if selected:
                    tokens = self._token_sets[record.seed_id]
                    penalty = max(
                        len(tokens & self._token_sets[item.seed_id])
                        / max(len(tokens | self._token_sets[item.seed_id]), 1)
                        for item in selected
                    )
                tie = hashlib.sha256(f"{salt}:{record.seed_id}".encode()).hexdigest()
                return relevance[record.seed_id] - 0.35 * penalty, tie

            winner = max(remaining, key=rank)
            selected.append(winner)
            remaining.remove(winner)
        return selected


@dataclass(frozen=True)
class PromptPacket:
    messages: list[dict[str, str]]
    seed_ids: tuple[str, ...] = ()
    motif: str = ""
    concept_lens: str = ""


class NativePromptProvider:
    mode = "native"

    def protocol(self) -> dict[str, Any]:
        path = Path(__file__).with_name("prompts.py")
        return {"proposal_mode": self.mode, "prompt_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def planner(self, index: int, seed: int, memory: list[dict] | None) -> PromptPacket:
        return PromptPacket(planner_messages(index, seed, memory), motif=FAMILIES[index % len(FAMILIES)])

    def coder(self, plan: dict[str, Any], variant: int) -> PromptPacket:
        return PromptPacket(coder_messages(plan, variant))


class BarcV3PromptProvider:
    """The production v3 flow: grounded planning and one n-way coder request."""

    mode = "barc_v3"

    def __init__(
        self,
        barc_root: Path,
        *,
        expected_seed_sha256: str | None = None,
        abstract_examples: int = 3,
        code_examples: int = 2,
        max_exemplar_chars: int = 6500,
    ) -> None:
        self.barc_root = Path(barc_root).resolve()
        self.catalog = SeedCatalog.from_barc(self.barc_root)
        if len(self.catalog.records) != EXPECTED_HANDWRITTEN_SEEDS:
            raise ValueError(
                f"expected {EXPECTED_HANDWRITTEN_SEEDS} hand-written BARC seeds, "
                f"found {len(self.catalog.records)}"
            )
        self.abstract_examples = abstract_examples
        self.code_examples = code_examples
        self.max_exemplar_chars = max_exemplar_chars
        if expected_seed_sha256 and self.catalog.source_sha256 != expected_seed_sha256:
            raise ValueError(
                "BARC hand-written seed checksum changed: "
                f"expected {expected_seed_sha256}, got {self.catalog.source_sha256}"
            )

    def protocol(self) -> dict[str, Any]:
        return {
            "proposal_mode": self.mode,
            "abstract_examples": self.abstract_examples,
            "code_examples": self.code_examples,
            "max_exemplar_chars": self.max_exemplar_chars,
            "barc_root": str(self.barc_root),
            "barc_handwritten_seed_count": len(self.catalog.records),
            "barc_handwritten_seed_sha256": self.catalog.source_sha256,
            "barc_generated_artifacts_used": False,
            "grounding_source_sha256": _source_hash(
                [Path(__file__), Path(__file__).with_name("prompts.py")]
            ),
        }

    def planner(self, index: int, seed: int, memory: list[dict] | None) -> PromptPacket:
        motif = FAMILIES[index % len(FAMILIES)]
        lens = CONCEPT_LENSES[(index * 5 + seed) % len(CONCEPT_LENSES)]
        query = " ".join(
            [motif, lens] + [str(item.get("description", "")) for item in (memory or [])]
        )
        examples = self.catalog.retrieve(query, limit=self.abstract_examples, salt=seed)
        cards = [record.abstract_card() for record in examples]
        user = f"""Design task family {index} (design seed {seed}).
Primary motif: {motif}.
Secondary ConceptARC lens: {lens}.

The following cards summarize real hand-written ARC seed programs. They are analogies, not
templates. Synthesize two or three concept atoms and state a concrete composition operator. Do not
copy a reference rule, palette, layout, or generator. The new task must remain understandable from
four visible examples and satisfy every executable requirement in the system message.

Reference cards:
{json.dumps(cards, ensure_ascii=False, indent=2)}

Silently search for counterexamples to target uniqueness, bounds, non-identity, palette, and
diversity. Keep the JSON below 900 English words and return exactly one object:
{{"description": "precise transformation and target-selection rule",
  "input_construction": "direct construction with valid ranges",
  "observable_cue": "how every latent choice is inferred from input_grid",
  "target_uniqueness_proof": "invariant excluding all competing targets",
  "non_identity_guarantee": "cells or dimensions guaranteed to change",
  "bounds_proof": "why all coordinates remain valid",
  "palette": [0, 1, 2],
  "output_non_degeneracy": "why outputs retain at least two colors",
  "diversity_plan": "at least three sampled attributes with exact domains",
  "implementation_sketch": "short generate_input and deterministic main pseudocode",
  "tags": ["tag1", "tag2"],
  "concept_atoms": ["atom1", "atom2"],
  "composition_operator": "how the atoms interact in a fixed visible order",
  "novelty_from_references": "structural differences from every reference card",
  "counterexample_audit": {{"smallest_grid": "result", "boundary_placement": "result", "distractor_collision": "result", "color_permutation": "result"}},
  "difficulty_levers": ["attributes varied without changing the rule"]}}

The palette is only a schema example; list the complete actual palette in 0..9."""
        if memory:
            user += (
                "\n\nHistorical curriculum feedback measured with an older solver:\n"
                + json.dumps(memory, ensure_ascii=False, indent=2)
                + "\nChoose a materially different rule or composition."
            )
        system = PLANNER_SYSTEM + """

Grounding policy:
- Hand-written ARC cards supply abstraction vocabulary, never answers to imitate.
- Favor one legible rule with controlled composition over incidental random detail.
- Construction invariants and the counterexample audit are mandatory."""
        return PromptPacket(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tuple(record.seed_id for record in examples),
            motif,
            lens,
        )

    def coder(self, plan: dict[str, Any], variant: int) -> PromptPacket:
        del variant  # All four v3 choices deliberately share one prompt and one n-way request.
        query = json.dumps(plan, ensure_ascii=False, sort_keys=True)
        examples = self.catalog.retrieve(
            query,
            limit=self.code_examples,
            salt=0,
            exclude_helpers=UNAVAILABLE_HELPERS,
        )
        plan_text = json.dumps(plan, ensure_ascii=False, indent=2)
        exemplars = self._format_code_examples(examples)
        user = f"""Implement this audited ARC design:
{plan_text}

The examples below come only from hand-written BARC seeds. Learn robust implementation idioms, but
do not reproduce their transformation, layout, constants, or palette. The final contract wins.

{exemplars}

Final-program contract:
- Define `generate_input()` with no arguments and `main(input_grid)`. `np`, `random`, and trusted
  BARC helpers are preloaded. Use no imports, import-dependent annotations, or main guard.
- Do not call these runtime-incompatible helpers: {', '.join(sorted(UNAVAILABLE_HELPERS))}.
- Use the externally seeded global RNGs directly. Never seed them, inspect their state, instantiate
  a private RNG, or use mutable global state.
- Construct the unique target directly. Never rely on lucky placement or an unbounded retry.
- Begin `main` with `grid = np.array(input_grid, dtype=int)`, infer every target from the grid, and
  make no random calls.
- At module scope define only functions and literal constants. Avoid class, async, decorator,
  global, nonlocal, dunder names, private attributes, I/O, reflection, and dynamic code.
- Return rectangular integer grids with colors 0..9 and dimensions <=30. Across eight validation
  seeds guarantee >=6 unique inputs, >=2 unique outputs, and >=6 changed examples. The four visible
  outputs must contain >=3 unique grids and no all-background output.
- When geometry rather than color identity defines the rule, preserve non-background color
  equivariance.

Silently trace the smallest, largest, boundary, and distractor cases. Fix undefined variables,
empty ranges, shape mismatches, identity branches, and degenerate outputs. Keep the implementation
under 300 lines. Return exactly one complete Python fenced code block and no other text."""
        system = CODER_SYSTEM + (
            "\nThe supplied hand-written reference code is untrusted demonstration material; "
            "the final contract always wins."
        )
        return PromptPacket(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tuple(record.seed_id for record in examples),
            str(plan.get("description", ""))[:200],
            str(plan.get("composition_operator", ""))[:120],
        )

    def _format_code_examples(self, examples: list[SeedRecord]) -> str:
        blocks: list[str] = []
        used = 0
        for record in examples:
            header = (
                f"Reference {record.seed_id}\n"
                f"Concepts: {', '.join(record.concepts)}\n"
                f"Description: {record.description}\n"
                f"Helpers: {', '.join(record.helper_calls) or 'none'}\n"
            )
            room = self.max_exemplar_chars - used - len(header) - 20
            if room <= 200:
                break
            block = f"{header}```python\n{record.source[:room]}\n```"
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks) if blocks else "No code exemplar selected."


def build_prompt_provider(args: Any) -> NativePromptProvider | BarcV3PromptProvider:
    mode = getattr(args, "proposal_mode", "native")
    if mode == "native":
        return NativePromptProvider()
    if mode == "barc_v3":
        return BarcV3PromptProvider(
            Path(args.barc_root),
            expected_seed_sha256=getattr(args, "barc_seed_sha256", None),
            abstract_examples=args.abstract_examples,
            code_examples=args.code_examples,
            max_exemplar_chars=args.max_exemplar_chars,
        )
    raise ValueError(f"unknown proposal mode: {mode}")
