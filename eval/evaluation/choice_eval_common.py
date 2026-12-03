"""Deterministic final-choice extraction shared by local MCQ evaluators."""

from __future__ import annotations

import json
import re
from typing import Any


JSON_CHOICE_INSTRUCTION = (
    'Return only a JSON object whose "answer" value is the choice letter, '
    'for example {"answer":"B"}.'
)


def normalize_choice(value: Any, valid_letters: str = "ABCDE") -> str | None:
    letters = re.escape(valid_letters.upper())
    match = re.fullmatch(
        rf"\s*(?:OPTION|CHOICE)?\s*\(?\s*([{letters}])\s*\)?[.。]?\s*",
        str(value),
        flags=re.IGNORECASE,
    )
    return match.group(1).upper() if match else None


def extract_choice(response: Any, valid_letters: str = "ABCDE") -> str | None:
    """Extract a terminal MCQ choice, preferring the last JSON object."""

    text = str(response).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    decoder = json.JSONDecoder()
    candidates = [text]
    candidates.extend(text[index:] for index, char in enumerate(text) if char == "{")
    for candidate in reversed(candidates):
        try:
            value, _ = decoder.raw_decode(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            for key in ("answer", "choice", "option"):
                if key in value:
                    choice = normalize_choice(value[key], valid_letters)
                    if choice:
                        return choice

    direct = normalize_choice(text, valid_letters)
    if direct:
        return direct
    letters = re.escape(valid_letters.upper())
    matches = re.findall(
        rf"(?i)(?:final answer|answer|choice|option|答案|选项)"
        rf"\s*(?:is|:|：|为|是)?\s*\(?([{letters}])\)?",
        text,
    )
    return matches[-1].upper() if matches else None
