"""Static checks and isolated execution for generated I-RAVEN-Mesh DSL programs."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sandbox import UnsafeCode, bubblewrap_available, strip_top_level_main_guard

FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Global,
    ast.Nonlocal,
    ast.Lambda,
)
FORBIDDEN_NAMES = {
    "__builtins__", "breakpoint", "compile", "delattr", "dir", "eval", "exec", "exit",
    "getattr", "globals", "help", "input", "locals", "memoryview", "open", "print", "quit",
    "setattr", "vars", "__import__",
}
DSL_CALLS = {"component", "raven_task", "rule"}
SAFE_CALLS = {
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len",
    "list", "map", "max", "min", "range", "reversed", "round", "set", "sorted", "str", "sum",
    "tuple", "zip",
}
SAFE_METHODS = {
    "append": (1, 1),
    "extend": (1, 1),
    "copy": (0, 0),
    "get": (1, 2),
    "sort": (0, 0),
}


class RavenProgramError(RuntimeError):
    def __init__(self, message: str, validation_stage: str) -> None:
        super().__init__(message)
        self.validation_stage = validation_stage


class _FunctionCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.names.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        pass

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        pass


def _nested_functions(body: list[ast.stmt]) -> set[str]:
    collector = _FunctionCollector()
    for statement in body:
        collector.visit(statement)
    return collector.names


class _Visitor(ast.NodeVisitor):
    def __init__(self, functions: set[str]) -> None:
        self.function_scopes = [functions]

    @property
    def functions(self) -> set[str]:
        return set().union(*self.function_scopes)

    def visit(self, node: ast.AST) -> Any:
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeCode(f"forbidden syntax: {type(node).__name__} at line {getattr(node, 'lineno', '?')}")
        return super().visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
            raise UnsafeCode(f"forbidden name {node.id!r} at line {node.lineno}")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name in FORBIDDEN_NAMES or node.name.startswith("__"):
            raise UnsafeCode(f"forbidden function name {node.name!r} at line {node.lineno}")
        if node.decorator_list:
            raise UnsafeCode(f"function decorators are forbidden at line {node.lineno}")
        self.function_scopes.append(self.functions | _nested_functions(node.body) | {node.name})
        try:
            self.generic_visit(node)
        finally:
            self.function_scopes.pop()

    @staticmethod
    def _rng_attribute(node: ast.Attribute) -> bool:
        return (
            isinstance(node.value, ast.Name)
            and node.value.id == "rng"
            and node.attr in {"choice", "randint"}
        )

    @staticmethod
    def _safe_method(node: ast.Attribute) -> bool:
        return (
            node.attr in SAFE_METHODS
            and isinstance(node.value, (ast.Name, ast.List, ast.Dict, ast.Set))
            and not (isinstance(node.value, ast.Name) and node.value.id == "rng")
        )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if not (self._rng_attribute(node) or self._safe_method(node)):
            raise UnsafeCode(f"forbidden attribute call at line {node.lineno}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            if node.func.id not in self.functions | DSL_CALLS | SAFE_CALLS:
                raise UnsafeCode(f"call to {node.func.id!r} is forbidden at line {node.lineno}")
        elif isinstance(node.func, ast.Attribute) and self._rng_attribute(node.func):
            pass
        elif isinstance(node.func, ast.Attribute) and self._safe_method(node.func):
            minimum, maximum = SAFE_METHODS[node.func.attr]
            if not minimum <= len(node.args) <= maximum:
                raise UnsafeCode(f"invalid {node.func.attr} call at line {node.lineno}")
            if node.func.attr == "sort":
                if any(keyword.arg != "reverse" for keyword in node.keywords) or any(
                    not isinstance(keyword.value, ast.Constant)
                    or not isinstance(keyword.value.value, bool)
                    for keyword in node.keywords
                ):
                    raise UnsafeCode(f"only sort(reverse=<bool>) is allowed at line {node.lineno}")
            elif node.keywords:
                raise UnsafeCode(f"keyword arguments are forbidden for {node.func.attr} at line {node.lineno}")
        else:
            raise UnsafeCode(f"indirect calls are forbidden at line {node.lineno}")
        self.generic_visit(node)


def validate_raven_source(code: str, max_chars: int = 30_000) -> None:
    if not isinstance(code, str) or not code.strip():
        raise UnsafeCode("program is empty")
    if len(code) > max_chars:
        raise UnsafeCode(f"program exceeds {max_chars} characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise UnsafeCode(f"syntax error: {exc.msg} at line {exc.lineno}") from exc
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    if "build_task" not in functions:
        raise UnsafeCode("missing required top-level function: build_task")
    _Visitor(functions).visit(tree)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                raise UnsafeCode(f"function decorators are forbidden at line {node.lineno}")
            if node.name == "build_task":
                arguments = node.args.posonlyargs + node.args.args
                if len(arguments) != 1 or arguments[0].arg != "rng" or node.args.vararg or node.args.kwarg:
                    raise UnsafeCode("build_task must have exactly one argument named rng")
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            try:
                ast.literal_eval(node.value)
            except (ValueError, TypeError) as exc:
                raise UnsafeCode(f"top-level assignments must be literals at line {node.lineno}") from exc
            continue
        raise UnsafeCode(f"only functions and literal constants are allowed at top level (line {node.lineno})")


@dataclass(frozen=True)
class RavenSandboxConfig:
    generator_root: Path
    mode: str = "auto"
    timeout_seconds: float = 60.0
    cpu_seconds: int = 45
    memory_mb: int = 2048
    validation_seeds: int = 4
    max_output_bytes: int = 4 * 1024 * 1024


def _worker_command(config: RavenSandboxConfig) -> tuple[list[str], str]:
    worker = Path(__file__).with_name("raven_sandbox_worker.py").resolve()
    source = (Path(config.generator_root) / "I-RAVEN").resolve()
    base = [sys.executable, "-I", str(worker), str(source)]
    if config.mode not in {"auto", "subprocess", "bwrap"}:
        raise ValueError("sandbox mode must be auto, subprocess, or bwrap")
    use_bwrap = config.mode == "bwrap" or (config.mode == "auto" and bubblewrap_available())
    if not use_bwrap:
        return base, "subprocess"
    if not bubblewrap_available():
        raise RuntimeError("bubblewrap was requested but is unavailable on this host")
    return [
        shutil.which("bwrap") or "bwrap", "--ro-bind", "/", "/", "--tmpfs", "/tmp",
        "--proc", "/proc", "--dev", "/dev", "--unshare-all", "--die-with-parent", *base,
    ], "bwrap"


def run_raven_program(code: str, seeds: list[int], config: RavenSandboxConfig) -> dict[str, Any]:
    code, stripped_main_guard = strip_top_level_main_guard(code)
    validate_raven_source(code)
    if len(seeds) != config.validation_seeds:
        raise ValueError(f"expected {config.validation_seeds} RAVEN validation seeds")
    source = Path(config.generator_root) / "I-RAVEN"
    if not (source / "main.py").is_file():
        raise FileNotFoundError(f"I-RAVEN-Mesh generator not found: {source}")
    command, isolation = _worker_command(config)
    payload = {
        "code": code,
        "seeds": seeds,
        "cpu_seconds": config.cpu_seconds,
        "memory_mb": config.memory_mb,
    }
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "MPLCONFIGDIR": "/tmp/matplotlib-iraven",
    }
    try:
        result = subprocess.run(
            command,
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=config.timeout_seconds,
            env=environment,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RavenProgramError(
            f"RAVEN program exceeded {config.timeout_seconds:.1f}s wall timeout", "timeout"
        ) from exc
    if len(result.stdout.encode("utf-8", errors="replace")) > config.max_output_bytes:
        raise RuntimeError("RAVEN sandbox output exceeded byte limit")
    try:
        response = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        stderr = result.stderr[-1000:].replace("\n", " ")
        raise RavenProgramError(
            f"RAVEN sandbox returned invalid JSON (exit={result.returncode}): {stderr}",
            "infrastructure",
        ) from exc
    if result.returncode != 0 or not response.get("ok"):
        raise RavenProgramError(
            f"RAVEN sandbox rejected program: {response.get('error', result.stderr[-1000:])}",
            str(response.get("validation_stage", "python")),
        )
    response["isolation"] = isolation
    response["normalizations"] = {"stripped_main_guard": stripped_main_guard}
    return response
