"""Complete paired score fixtures for reward and export contract tests."""

from proposer_arc_raven_math_visual_reward.arc_scoring import EVALUATION_PROTOCOL, PROMPT_VERSION, bridging_reward


def paired_score(k_t=8, k_v=4, n=8, **fields):
    branches = {}
    for modality, k in (("text", k_t), ("visual", k_v)):
        branches[modality] = {
            "status": "ok", "samples": n, "successes": k, "success_rate": k / n,
            "completed_samples": n, "failed_samples": 0,
            "attempts": [{"sample_index": i, "seed": 42 + i, "modality": modality,
                          "request_status": "ok", "exact": i < k} for i in range(n)],
        }
    visual = branches["visual"].copy()
    branches["visual"].pop("attempts")
    return {**visual, "modalities": branches, "evaluation_protocol": EVALUATION_PROTOCOL,
            "prompt_version": PROMPT_VERSION, "a_t": k_t / n, "a_v": k_v / n,
            "modality_gap": (k_t - k_v) / n, "visual_bridging_reward": bridging_reward(k_t / n, k_v / n),
            **fields}
