"""ARC paired-evaluation contract and generation reward."""

import math

from .arc_prompts import PROMPT_VERSION

EVALUATION_PROTOCOL = "arc_paired_visual_bridging_v1"


def bridging_reward(a_t: float, a_v: float) -> float:
    """Intermediate visual difficulty weighted by a positive modality gap."""
    if not all(math.isfinite(a) and 0 <= a <= 1 for a in (a_t, a_v)):
        raise ValueError("modality success rates must be finite and in [0, 1]")
    return 4 * a_v * max(a_t - a_v, 0.0)


def paired_rates(record: dict, samples: int | None = None) -> tuple[float, float] | None:
    """Return (a_t, a_v) only for complete, aligned mirror evaluations.

    Legacy/missing/partial branches cannot provide generation credit or enter
    Solver training. Top-level counts and attempts remain the visual branch.
    """
    if (record.get("status") != "ok"
            or record.get("evaluation_protocol") != EVALUATION_PROTOCOL
            or record.get("prompt_version") != PROMPT_VERSION):
        return None
    branches = record.get("modalities", {})
    rates, seeds = {}, {}
    for modality in ("text", "visual"):
        branch = branches.get(modality, {})
        n, k = branch.get("samples"), branch.get("successes")
        if (branch.get("status") != "ok" or type(n) is not int or type(k) is not int
                or n <= 0 or not 0 <= k <= n or (samples is not None and n != samples)
                or branch.get("completed_samples") != n or branch.get("failed_samples") != 0):
            return None
        attempts = record.get("attempts", []) if modality == "visual" else branch.get("attempts", [])
        if (len(attempts) != n or any(
            a.get("sample_index") != i or a.get("modality") != modality
            or a.get("request_status") != "ok" or type(a.get("seed")) is not int
            for i, a in enumerate(attempts)
        ) or sum(bool(a.get("exact")) for a in attempts) != k):
            return None
        rates[modality] = k / n
        seeds[modality] = [a["seed"] for a in attempts]
    if seeds["text"] != seeds["visual"]:
        return None
    visual = branches["visual"]
    if any(record.get(key) != visual.get(key) for key in (
        "samples", "successes", "completed_samples", "failed_samples"
    )):
        return None
    return rates["text"], rates["visual"]


def valid_visual_cache(cache: dict, task_id: str, samples: int) -> bool:
    """Check branch provenance before reusing ARC trajectories for training."""
    return (
        cache.get("version") == 1
        and cache.get("task_id") == task_id
        and cache.get("modality") == "visual"
        and cache.get("prompt_version") == PROMPT_VERSION
        and cache.get("evaluation_protocol") == EVALUATION_PROTOCOL
        and len(cache.get("responses", [])) == samples
    )
