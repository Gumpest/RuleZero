"""Static checks and isolated subprocess execution for generated programs."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Global,
    ast.Nonlocal,
)
FORBIDDEN_NAMES = {
    "__builtins__",
    "breakpoint",
    "compile",
    "delattr",
    "dir",
    "eval",
    "exec",
    "exit",
    "getattr",
    "globals",
    "help",
    "input",
    "locals",
    "memoryview",
    "open",
    "print",
    "quit",
    "setattr",
    "vars",
    "__import__",
}
FORBIDDEN_ATTRIBUTES = {
    "ctypes",
    "data",
    "dump",
    "dumps",
    "fromfile",
    "load",
    "loads",
    "memmap",
    "save",
    "savez",
    "savez_compressed",
    "seterrcall",
    "show_config",
    "source",
    "tofile",
}
FORBIDDEN_CALLS = {"show_colored_grid", "visualize"}


class UnsafeCode(ValueError):
    pass


def _is_main_guard(node: ast.If) -> bool:
    """Return whether *node* is exactly an ``if __name__ == '__main__'`` guard."""
    if node.orelse:
        return False
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    if len(test.comparators) != 1:
        return False
    left, right = test.left, test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    ) or (
        isinstance(right, ast.Name)
        and right.id == "__name__"
        and isinstance(left, ast.Constant)
        and left.value == "__main__"
    )


def strip_top_level_main_guard(code: str) -> tuple[str, bool]:
    """Remove exact top-level main guards used only for manual testing."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
        return code, False
    spans = [
        (node.lineno, node.end_lineno or node.lineno)
        for node in tree.body
        if isinstance(node, ast.If) and _is_main_guard(node)
    ]
    if not spans:
        return code, False
    removed = {line for start, end in spans for line in range(start, end + 1)}
    lines = code.splitlines(keepends=True)
    clean = "".join(line for number, line in enumerate(lines, 1) if number not in removed).strip()
    return clean, True


class _SafetyVisitor(ast.NodeVisitor):
    def visit(self, node: ast.AST) -> Any:
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeCode(f"forbidden syntax: {type(node).__name__} at line {getattr(node, 'lineno', '?')}")
        return super().visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
            raise UnsafeCode(f"forbidden name {node.id!r} at line {node.lineno}")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRIBUTES:
            raise UnsafeCode(f"forbidden attribute {node.attr!r} at line {node.lineno}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            raise UnsafeCode(f"forbidden call {node.func.id!r} at line {node.lineno}")
        self.generic_visit(node)


def validate_source(code: str, max_chars: int = 50_000) -> None:
    if not isinstance(code, str) or not code.strip():
        raise UnsafeCode("program is empty")
    if len(code) > max_chars:
        raise UnsafeCode(f"program exceeds {max_chars} characters")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise UnsafeCode(f"syntax error: {exc.msg} at line {exc.lineno}") from exc
    _SafetyVisitor().visit(tree)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                raise UnsafeCode(f"function decorators are forbidden at line {node.lineno}")
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            try:
                ast.literal_eval(value)
            except (ValueError, TypeError) as exc:
                raise UnsafeCode(f"top-level assignments must be literals at line {node.lineno}") from exc
            continue
        raise UnsafeCode(f"only functions and literal constants are allowed at top level (line {node.lineno})")
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    missing = {"main", "generate_input"} - functions
    if missing:
        raise UnsafeCode(f"missing required top-level functions: {sorted(missing)}")


@dataclass(frozen=True)
class SandboxConfig:
    common_path: Path
    mode: str = "auto"
    timeout_seconds: float = 30.0
    cpu_seconds: int = 20
    memory_mb: int = 2048
    max_output_bytes: int = 8 * 1024 * 1024


@lru_cache(maxsize=1)
def bubblewrap_available() -> bool:
    binary = shutil.which("bwrap")
    if not binary:
        return False
    try:
        result = subprocess.run(
            [
                binary,
                "--ro-bind",
                "/",
                "/",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--unshare-net",
                "--die-with-parent",
                "/bin/true",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _worker_command(config: SandboxConfig) -> tuple[list[str], str]:
    worker = Path(__file__).with_name("sandbox_worker.py").resolve()
    base = [sys.executable, "-I", str(worker), str(config.common_path.resolve())]
    if config.mode not in {"auto", "subprocess", "bwrap"}:
        raise ValueError("sandbox mode must be auto, subprocess, or bwrap")
    use_bwrap = config.mode == "bwrap" or (config.mode == "auto" and bubblewrap_available())
    if use_bwrap:
        if not bubblewrap_available():
            raise RuntimeError("bubblewrap was requested but is unavailable on this host")
        return (
            [
                shutil.which("bwrap") or "bwrap",
                "--ro-bind",
                "/",
                "/",
                "--tmpfs",
                "/tmp",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--unshare-all",
                "--die-with-parent",
                *base,
            ],
            "bwrap",
        )
    return base, "subprocess"


def run_program(code: str, seeds: list[int], config: SandboxConfig, max_dim: int = 30) -> dict[str, Any]:
    code, stripped_main_guard = strip_top_level_main_guard(code)
    validate_source(code)
    if not config.common_path.is_file():
        raise FileNotFoundError(f"BARC common library not found: {config.common_path}")
    command, isolation = _worker_command(config)
    payload = {
        "code": code,
        "seeds": seeds,
        "max_dim": max_dim,
        "cpu_seconds": config.cpu_seconds,
        "memory_mb": config.memory_mb,
    }
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    try:
        result = subprocess.run(
            command,
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=config.timeout_seconds,
            env=clean_env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"program exceeded {config.timeout_seconds:.1f}s wall timeout") from exc
    if len(result.stdout.encode("utf-8", errors="replace")) > config.max_output_bytes:
        raise RuntimeError("sandbox output exceeded byte limit")
    try:
        response = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        stderr = result.stderr[-1000:].replace("\n", " ")
        raise RuntimeError(f"sandbox returned invalid JSON (exit={result.returncode}): {stderr}") from exc
    if result.returncode != 0 or not response.get("ok"):
        detail = response.get("error", result.stderr[-1000:])
        raise RuntimeError(f"sandbox rejected program: {detail}")
    response["isolation"] = isolation
    response["normalizations"] = {"stripped_main_guard": stripped_main_guard}
    return response
