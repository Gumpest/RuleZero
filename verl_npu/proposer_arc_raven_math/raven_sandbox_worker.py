"""Isolated worker that executes a generated DSL program and the trusted RAVEN engine."""

from __future__ import annotations

import base64
import builtins
import contextlib
import copy
import hashlib
import io
import json
import random
import resource
import site
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(site.getusersitepackages())
from raven_dsl import component, normalize_spec, raven_task, rule, rule_family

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
    # Do not lower RLIMIT_NPROC here. Linux accounts threads against this
    # per-user limit, and trusted NumPy/Matplotlib/OpenCV generator code may
    # create internal worker threads after startup. Generated programs cannot
    # import modules or call process APIs because raven_sandbox.py admits only
    # the small DSL and safe builtins.
    if hasattr(resource, "RLIMIT_NOFILE"):
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))


def _rules(spec, wrapper):
    groups = []
    for index, component_spec in enumerate(spec["components"]):
        ordered = [component_spec[key] for key in ("number_position", "type", "size", "color")]
        groups.append([
            wrapper(item["name"], item["attribute"], [item["value"]] if item["value"] is not None else None, index)
            for item in ordered
        ])
    index = len(groups)
    mesh_rule = spec["mesh"]
    groups.append([
        wrapper(
            mesh_rule["name"], mesh_rule["attribute"],
            [mesh_rule["value"]] if mesh_rule["value"] is not None else None, index,
        ),
        wrapper("Constant", "Type", None, index),
        wrapper("Constant", "Size", None, index),
        wrapper("Constant", "Color", None, index),
    ])
    return groups


def _png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _montages(images: np.ndarray) -> tuple[str, str]:
    panels = [Image.fromarray(image.astype(np.uint8), mode="L").convert("RGB") for image in images]
    gap = 6
    context = Image.new("RGB", (3 * 160 + 4 * gap, 3 * 160 + 4 * gap), "#d0d0d0")
    for index, panel in enumerate(panels[:8]):
        row, column = divmod(index, 3)
        context.paste(panel, (gap + column * (160 + gap), gap + row * (160 + gap)))
    missing = Image.new("RGB", (160, 160), "#eeeeee")
    draw = ImageDraw.Draw(missing)
    draw.text((72, 68), "?", fill="black")
    context.paste(missing, (gap + 2 * (160 + gap), gap + 2 * (160 + gap)))

    label_height = 20
    choices = Image.new("RGB", (4 * 160 + 5 * gap, 2 * (160 + label_height) + 3 * gap), "#d0d0d0")
    draw = ImageDraw.Draw(choices)
    for index, panel in enumerate(panels[8:]):
        row, column = divmod(index, 4)
        x = gap + column * (160 + gap)
        y = gap + row * (160 + label_height + gap)
        draw.rectangle((x, y, x + 159, y + label_height - 1), fill="white")
        draw.text((x + 75, y + 3), chr(ord("A") + index), fill="black")
        choices.paste(panel, (x, y + label_height))
    return _png(context), _png(choices)


def _generate(spec, seed: int, source: Path) -> dict:
    sys.path.insert(0, str(source))
    try:
        import main as generator
        import solver as raven_solver
        from Rule import Rule_Wrapper
    finally:
        sys.path.pop(0)

    calls = 0

    def forced_rules(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise ValueError("the requested rules are incompatible with this configuration")
        return _rules(spec, Rule_Wrapper)

    def forced_distractors(_count, _contains_mesh, available, component_count):
        selected = []
        for descriptor in spec["distractors"]:
            owner, attribute = descriptor.split(".")
            component_index = component_count - 1 if owner == "mesh" else int(owner)
            match = next(
                (item for item in available if item[0] == component_index and item[1] == attribute),
                None,
            )
            if match is None:
                raise ValueError(f"distractor {descriptor} is not modifiable under the requested rules")
            selected.append(match)
        return selected

    builders = {
        "center_single": generator.build_center_single,
        "distribute_four": generator.build_distribute_four,
        "distribute_nine": generator.build_distribute_nine,
        "left_center_single_right_center_single": generator.build_left_center_single_right_center_single,
        "up_center_single_down_center_single": generator.build_up_center_single_down_center_single,
        "in_center_single_out_center_single": generator.build_in_center_single_out_center_single,
        "in_distribute_four_out_center_single": generator.build_in_distribute_four_out_center_single,
    }
    original_rules = generator.sample_rules
    original_distractors = generator.select_modifiable_attributes
    original_solver = generator.solve
    solver_audit = {}

    def audited_solver(rule_groups, context, candidates):
        scores = []
        for candidate in candidates:
            score = 0
            for rules in rule_groups:
                number_position = rules[0]
                score += raven_solver.check_num_pos(number_position, context, candidate)
                regenerate = number_position.attr == "Number" or number_position.name == "Arithmetic"
                for entity_rule, attribute in zip(rules[1:], ("Type", "Size", "Color"), strict=True):
                    score += raven_solver.check_entity(
                        entity_rule, context, candidate, attribute, regenerate
                    )
            scores.append(score)
        maximum = max(scores)
        solver_audit["scores"] = scores
        solver_audit["answers"] = [index for index, score in enumerate(scores) if score == maximum]
        return solver_audit["answers"][0]

    generator.sample_rules = forced_rules
    generator.select_modifiable_attributes = forced_distractors
    generator.solve = audited_solver
    try:
        with tempfile.TemporaryDirectory(prefix="iraven-") as directory:
            output = Path(directory) / "data"
            output.mkdir()
            (output / spec["configuration"]).mkdir()
            args = SimpleNamespace(
                seed=seed,
                mesh=2,
                position=True,
                color=True,
                type=True,
                size=True,
                position_train_set_rule="Constant",
                color_train_set_rule="Constant",
                type_train_set_rule="Constant",
                size_train_set_rule="Constant",
                num_samples=1,
                val=2,
                test=2,
                save_dir=str(output),
            )
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                generator.separate(args, {spec["configuration"]: builders[spec["configuration"]](True)})
            path = next(output.rglob("*.npz"))
            with np.load(path) as data:
                images = np.array(data["image"], copy=True)
                target = int(data["target"])
                modifications = np.array(data["meta_answer_mods"], copy=True)
    finally:
        generator.sample_rules = original_rules
        generator.select_modifiable_attributes = original_distractors
        generator.solve = original_solver

    if images.shape != (16, 160, 160) or not 0 <= target < 8:
        raise ValueError("generator did not produce 8 context and 8 answer panels")
    if len({image.tobytes() for image in images[8:]}) != 8:
        raise StagedError("answer", ValueError("answer candidates are not visually unique"))
    scores = modifications.reshape(8, -1, 5).sum(axis=(1, 2))
    zero = np.flatnonzero(scores == 0).tolist()
    if zero != [target] or any(score <= 0 for index, score in enumerate(scores) if index != target):
        raise StagedError("answer", ValueError("the target is not the unique unmodified answer"))
    if solver_audit.get("answers") != [target]:
        raise StagedError(
            "answer",
            ValueError(f"official rule checks do not identify a unique target: {solver_audit.get('answers')}"),
        )
    context_png, choices_png = _montages(images)
    digest = hashlib.sha256(images.tobytes() + bytes([target])).hexdigest()
    return {"target": target, "context_png": context_png, "choices_png": choices_png, "task_hash": digest}


def execute(payload: dict, source: Path) -> dict:
    _limit_resources(int(payload["cpu_seconds"]), int(payload["memory_mb"]))
    namespace = {
        "__builtins__": SAFE_BUILTINS,
        "component": component,
        "raven_task": raven_task,
        "rule": rule,
    }
    code = str(payload["code"])
    with _stage("python"):
        exec(compile(code, "<generated_raven_program>", "exec"), namespace, namespace)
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
        raise StagedError("family", ValueError("validation seeds changed the RAVEN rule family"))

    tasks = []
    for seed, spec in zip(map(int, payload["seeds"]), specs, strict=True):
        with _stage("generator"):
            task = _generate(spec, seed, source)
        if not tasks:
            with _stage("generator"):
                rerendered = _generate(spec, seed, source)
            if (task["task_hash"], task["target"]) != (
                rerendered["task_hash"], rerendered["target"]
            ):
                raise StagedError(
                    "determinism", ValueError("official renderer is nondeterministic for the visible seed")
                )
        tasks.append(task)
    if len({task["task_hash"] for task in tasks}) != len(tasks):
        raise StagedError(
            "diversity", ValueError("different validation seeds produced duplicate RAVEN tasks")
        )
    if len({task["target"] for task in tasks}) < min(2, len(tasks)):
        raise StagedError(
            "diversity", ValueError("correct-answer positions lack diversity across validation seeds")
        )
    visible = tasks[0]
    return {
        "ok": True,
        "spec": specs[0],
        "validation_specs": specs,
        "task": {key: visible[key] for key in ("target", "context_png", "choices_png")},
        "task_hash": visible["task_hash"],
        "validation_task_hashes": [task["task_hash"] for task in tasks],
        "validation_targets": [task["target"] for task in tasks],
    }


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        result = execute(payload, Path(sys.argv[1]))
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
