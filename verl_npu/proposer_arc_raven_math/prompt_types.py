"""Task-neutral prompt-provider records used by the proposal pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptPacket:
    messages: list[dict[str, str]]
    seed_ids: tuple[str, ...] = ()
    motif: str = ""
    concept_lens: str = ""
