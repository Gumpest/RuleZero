"""Isolated worker for generated DynaMath DSL programs and trusted rendering."""

from __future__ import annotations

import builtins
import contextlib
import copy
import json
import random
import resource
import sys
import traceback
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE_ROOT))

from proposer_arc_raven_math_visual_reward.dynamath_dsl import math_task, normalize_spec, rule_family
from proposer_arc_raven_math_visual_reward.dynamath_render import render_bundle, style_counterfactual


SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "Exception", "float", "int",
        "isinstance", "len", "list", "map", "max", "min", "range", "reversed", "round",
        "set", "sorted", "str", "sum", "tuple", "ValueError", "zip",
    )
}


class StagedError(Exception):
    def __init__(self, stage: str, cause: Exception) -> None:
        super().__init__(str(cause))
        self.stage = stage
        self.cause = cause


@contextlib.contextmanager
def _stage(name: str):
    try:
        yield
    except StagedError:
        raise
    except Exception as exc:
        raise StagedError(name, exc) from exc


class SafeRNG:
    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def choice(self, values):
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError("rng.choice requires a non-empty list or tuple")
        return copy.deepcopy(self._rng.choice(values))

    def randint(self, start: int, stop: int) -> int:
        return self._rng.randint(start, stop)


def _limit_resources(cpu_seconds: int, memory_mb: int) -> None:
    memory = memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if hasattr(resource, "RLIMIT_NOFILE"):
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))


def _summary(bundle: dict) -> dict:
    return {
        "bundle_hash": bundle["bundle_hash"],
        "demo_answers": [item["answer"] for item in bundle["demos"]],
        "query_answer": bundle["query"]["answer"],
        "image_hashes": [item["image_sha256"] for item in bundle["demos"]]
        + [bundle["query"]["image_sha256"]],
    }


def execute(payload: dict) -> dict:
    _limit_resources(int(payload["cpu_seconds"]), int(payload["memory_mb"]))
    namespace = {"__builtins__": SAFE_BUILTINS, "math_task": math_task}
    code = str(payload["code"])
    with _stage("python"):
        exec(compile(code, "<generated_dynamath_program>", "exec"), namespace, namespace)
    build_task = namespace["build_task"]
    specs = []
    for raw_seed in payload["seeds"]:
        seed = int(raw_seed)
        with _stage("python"):
            first_value = build_task(SafeRNG(seed))
            repeated_value = build_task(SafeRNG(seed))
        with _stage("dsl"):
            first = normalize_spec(first_value)
            repeated = normalize_spec(repeated_value)
        if first != repeated:
            raise StagedError("determinism", ValueError(f"build_task is nondeterministic for seed {seed}"))
        specs.append(first)
    family = rule_family(specs[0])
    if any(rule_family(spec) != family for spec in specs[1:]):
        raise StagedError("family", ValueError("validation seeds changed the DynaMath rule family"))

    demo_count = int(payload["demo_count"])
    bundles = []
    for seed, spec in zip(map(int, payload["seeds"]), specs, strict=True):
        with _stage("renderer"):
            bundles.append(render_bundle(spec, seed, demo_count))
    with _stage("determinism"):
        rerendered = render_bundle(specs[0], int(payload["seeds"][0]), demo_count)
        if rerendered["bundle_hash"] != bundles[0]["bundle_hash"]:
            raise ValueError("trusted DynaMath renderer is nondeterministic")
    summaries = [_summary(bundle) for bundle in bundles]
    if len({item["bundle_hash"] for item in summaries}) != len(summaries):
        raise StagedError("diversity", ValueError("different validation seeds produced duplicate bundles"))
    if len({item["query_answer"] for item in summaries}) < min(2, len(summaries)):
        raise StagedError("diversity", ValueError("query answers lack diversity across validation seeds"))
    for item in summaries:
        answers = item["demo_answers"] + [item["query_answer"]]
        if len(set(answers)) != len(answers):
            raise StagedError("diversity", ValueError("demo/query answers must be distinct within a bundle"))
        if len(set(item["image_hashes"])) != len(item["image_hashes"]):
            raise StagedError("diversity", ValueError("demo/query images must be distinct within a bundle"))
    with _stage("counterfactual"):
        counterfactual = style_counterfactual(
            specs[0], int(payload["seeds"][0]), demo_count
        )
    return {
        "ok": True,
        "spec": specs[0],
        "validation_specs": specs,
        "task": bundles[0],
        "task_hash": bundles[0]["bundle_hash"],
        "validation": summaries,
        "style_counterfactual": counterfactual,
    }


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        result = execute(payload)
        sys.stdout.write(json.dumps(result, separators=(",", ":")))
        return 0
    except BaseException as exc:
        cause = exc.cause if isinstance(exc, StagedError) else exc
        sys.stdout.write(json.dumps({
            "ok": False,
            "validation_stage": exc.stage if isinstance(exc, StagedError) else "infrastructure",
            "error": f"{type(cause).__name__}: {cause}",
            "traceback": traceback.format_exc(limit=8)[-4000:],
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
