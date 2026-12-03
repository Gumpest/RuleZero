"""Internal process that executes one statically checked generated program."""

from __future__ import annotations

import builtins
import copy
import json
import random
import resource
import sys
import traceback
from pathlib import Path

import numpy as np


def _numpy_only_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Permit NumPy's internal lazy imports without opening general imports."""
    if level == 0 and (name == "numpy" or name.startswith("numpy.")):
        return builtins.__import__(name, globals, locals, fromlist, level)
    raise ImportError(f"sandbox blocked internal import: {name}")


SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "Exception",
        "filter",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "object",
        "pow",
        "range",
        "reversed",
        "round",
        "RuntimeError",
        "set",
        "slice",
        "sorted",
        "StopIteration",
        "str",
        "sum",
        "tuple",
        "ValueError",
        "zip",
    )
}
SAFE_BUILTINS["__import__"] = _numpy_only_import


def _limit_resources(cpu_seconds: int, memory_mb: int) -> None:
    memory = memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if hasattr(resource, "RLIMIT_NPROC"):
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    if hasattr(resource, "RLIMIT_NOFILE"):
        resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
    sys.setrecursionlimit(2000)


def _load_common(path: Path) -> dict[str, object]:
    # This trusted, local BARC file is loaded before generated code receives reduced builtins.
    namespace: dict[str, object] = {"__name__": "barc_common"}
    source = path.read_text(encoding="utf-8")
    exec(compile(source, str(path), "exec"), namespace, namespace)
    return {name: value for name, value in namespace.items() if not name.startswith("_")}


def _grid(value: object, max_dim: int) -> list[list[int]]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, list) or not 1 <= len(value) <= max_dim:
        raise ValueError("grid row count is invalid")
    if not isinstance(value[0], list) or not 1 <= len(value[0]) <= max_dim:
        raise ValueError("grid column count is invalid")
    width = len(value[0])
    clean: list[list[int]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("grid is not rectangular")
        clean_row = []
        for cell in row:
            if isinstance(cell, (bool, np.bool_)) or not isinstance(cell, (int, np.integer)):
                raise ValueError("grid contains a non-integer cell")
            integer = int(cell)
            if not 0 <= integer <= 9:
                raise ValueError("grid contains a color outside 0..9")
            clean_row.append(integer)
        clean.append(clean_row)
    return clean


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)


def _permuted(grid: list[list[int]], mapping: list[int]) -> list[list[int]]:
    return [[mapping[cell] for cell in row] for row in grid]


def execute(payload: dict[str, object], common_path: Path) -> dict[str, object]:
    _limit_resources(int(payload["cpu_seconds"]), int(payload["memory_mb"]))
    common = _load_common(common_path)
    namespace = {**common, "np": np, "random": random, "__builtins__": SAFE_BUILTINS}
    code = str(payload["code"])
    compiled = compile(code, "<generated_arc_program>", "exec")
    exec(compiled, namespace, namespace)
    generate_input = namespace["generate_input"]
    transform = namespace["main"]
    max_dim = int(payload["max_dim"])
    examples: list[dict[str, object]] = []
    equivariance_passes = 0
    equivariance_trials = 0
    for raw_seed in payload["seeds"]:
        seed = int(raw_seed)
        _seed(seed)
        first_input = _grid(generate_input(), max_dim)
        _seed(seed)
        repeated_input = _grid(generate_input(), max_dim)
        if first_input != repeated_input:
            raise ValueError(f"generate_input is nondeterministic for seed {seed}")
        first_output = _grid(transform(copy.deepcopy(first_input)), max_dim)
        second_output = _grid(transform(copy.deepcopy(first_input)), max_dim)
        if first_output != second_output:
            raise ValueError(f"main is nondeterministic or mutates hidden state for seed {seed}")
        examples.append({"seed": seed, "input": first_input, "output": first_output})

        # Diagnostic only: ARC tasks may legitimately assign semantics to fixed colors.
        permutation_rng = random.Random(seed ^ 0x5EED5EED)
        tail = list(range(1, 10))
        permutation_rng.shuffle(tail)
        mapping = [0, *tail]
        permuted_input = _permuted(first_input, mapping)
        expected = _permuted(first_output, mapping)
        try:
            observed = _grid(transform(copy.deepcopy(permuted_input)), max_dim)
            equivariance_passes += int(observed == expected)
        except Exception:
            pass
        equivariance_trials += 1
    return {
        "ok": True,
        "examples": examples,
        "color_equivariance": {"passes": equivariance_passes, "trials": equivariance_trials},
    }


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        result = execute(payload, Path(sys.argv[1]))
        sys.stdout.write(json.dumps(result, separators=(",", ":")))
        return 0
    except BaseException as exc:
        error = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8)[-4000:],
        }
        sys.stdout.write(json.dumps(error, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
