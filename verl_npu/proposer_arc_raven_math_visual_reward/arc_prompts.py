"""Approved ARC mirror v3 prompts shared by evaluation and Solver training.

Prompt and renderer match the original research protocol (2026-10-28).
Visual grids expose only dimensions and pixels; query labels are never read.
"""

import json
from io import BytesIO

from PIL import Image, ImageDraw


PROMPT_VERSION = "arc_mirror_v3_image_dimensions_metadata"
COLORS = {
    0: "#000000", 1: "#0074D9", 2: "#FF4136", 3: "#2ECC40",
    4: "#FFDC00", 5: "#AAAAAA", 6: "#F012BE", 7: "#FF851B",
    8: "#7FDBFF", 9: "#870C25",
}
INT_TO_SYM = {0: ".", **{i: chr(64 + i) for i in range(1, 10)}}
SYM_TO_INT = {v: k for k, v in INT_TO_SYM.items()}

COMMON_PROMPT = r"""You are solving an Abstraction and Reasoning Corpus (ARC) task.

Infer a transformation rule that is consistent with ALL demonstration input/output pairs.
Apply that rule to the query input. The output grid dimensions may differ from the input dimensions.
Do not assume that a particular transformation is intended before examining the demonstrations.

Color and output-symbol mapping:
"." = black (0); "A" = blue (1); "B" = red (2); "C" = green (3);
"D" = yellow (4); "E" = gray (5); "F" = pink (6); "G" = orange (7);
"H" = light blue (8); "I" = maroon (9).

Final answer requirements:
Put the final predicted output grid inside \boxed{}.
The content must be a valid JSON list of lists of strings, using ONLY ".", "A", "B", "C", "D", "E", "F", "G", "H", and "I".
For example: \boxed{[["A","."],[".","B"]]}.
Do not include explanations, markdown code fences, or other text in the final answer.
"""


def canonical_grid(grid):
    if not isinstance(grid, list) or not grid:
        raise ValueError("grid must be a nonempty list")
    if not isinstance(grid[0], list) or not grid[0]:
        raise ValueError("grid rows must be nonempty lists")
    width = len(grid[0])
    if len(grid) > 30 or width > 30:
        raise ValueError("grid exceeds the ARC 30x30 limit")
    result = []
    for row in grid:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("grid is not rectangular")
        cells = []
        for value in row:
            if isinstance(value, bool):
                raise ValueError("boolean is not a color")
            if isinstance(value, int) and 0 <= value <= 9:
                cells.append(value)
            elif isinstance(value, str) and value in SYM_TO_INT:
                cells.append(SYM_TO_INT[value])
            elif isinstance(value, str) and value in tuple(str(i) for i in range(10)):
                cells.append(int(value))
            else:
                raise ValueError(f"unknown color symbol: {value!r}")
        result.append(cells)
    return result


def grid_image(grid, cell_size=24, gap=2):
    grid = canonical_grid(grid)
    height, width = len(grid), len(grid[0])
    image = Image.new("RGB", (width * cell_size + (width + 1) * gap,
                              height * cell_size + (height + 1) * gap), "#111111")
    draw = ImageDraw.Draw(image)
    for y, row in enumerate(grid):
        for x, value in enumerate(row):
            x0, y0 = gap + x * (cell_size + gap), gap + y * (cell_size + gap)
            draw.rectangle((x0, y0, x0 + cell_size - 1, y0 + cell_size - 1), fill=COLORS[value])
    return image


def grid_dimensions(grid):
    grid = canonical_grid(grid)
    return f"Dimensions: {len(grid)}x{len(grid[0])}"


def symbolic_grid_metadata(grid):
    grid = canonical_grid(grid)
    symbols = [[INT_TO_SYM[v] for v in row] for row in grid]
    return (
        f"{grid_dimensions(grid)}\n"
        f"Python List: {json.dumps(symbols)}"
    )


def text_grid(grid):
    grid = canonical_grid(grid)
    symbols = [[INT_TO_SYM[v] for v in row] for row in grid]
    width = len(grid[0])
    border = "+" + "---+" * width
    ascii_lines = [border]
    for row in symbols:
        ascii_lines.extend(["|" + "".join(f" {v} |" for v in row), border])
    return (
        f"{symbolic_grid_metadata(grid)}\n"
        "ASCII Grid:\n" + "\n".join(ascii_lines)
    )


def build_solver_input(task, modality="visual"):
    """Return a VERL row before dataset image-placeholder expansion."""
    if modality not in ("text", "visual"):
        raise ValueError("modality must be text or visual")
    intro = (
        "Each grid is represented as a symbolic text matrix below."
        if modality == "text"
        else "Each grid is shown as a rendered image, together with its dimensions below."
    )
    parts = [COMMON_PROMPT + "\n" + intro]
    images = []

    def add_grid(label, grid):
        parts.append(f"\n--- {label} ---\n")
        if modality == "text":
            parts.append(text_grid(grid))
        else:
            parts.extend([grid_dimensions(grid), "<image>"])
            buffer = BytesIO()
            grid_image(grid).save(buffer, format="PNG")
            images.append({"bytes": buffer.getvalue()})

    for i, pair in enumerate(task["train"], 1):
        add_grid(f"Demonstration {i} Input", pair["input"])
        add_grid(f"Demonstration {i} Output", pair["output"])
    add_grid("Query Input", task["test"][0]["input"])
    parts.append("\nPredict the query output grid.")
    return {"prompt": [{"role": "user", "content": "".join(parts)}], "images": images}
