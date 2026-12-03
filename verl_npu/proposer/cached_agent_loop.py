"""Materialize exact proposer tokens without another inference request."""

from __future__ import annotations

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput

from .rl import load_solver_trajectory, load_trajectory


class ArcCachedProposerAgentLoop(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        extra = kwargs["extra_info"]
        record = load_trajectory(extra["trajectory_file"], extra["trajectory_sha256"])
        if record["source_global_step"] != extra["source_step"]:
            raise ValueError("proposer trajectory policy step mismatch")
        if (len(record["prompt_ids"]) > self.data_config.max_prompt_length
                or len(record["response_ids"]) > self.data_config.max_response_length):
            raise ValueError("proposer trajectory exceeds training sequence limits")
        return AgentLoopOutput(
            prompt_ids=record["prompt_ids"], response_ids=record["response_ids"],
            response_mask=record["response_mask"], response_logprobs=record["rollout_log_probs"],
            reward_score=extra["reward"], num_turns=2, metrics=AgentLoopMetrics(),
            extra_fields={"turn_scores": [], "tool_rewards": [],
                          "min_global_steps": record["source_global_step"],
                          "max_global_steps": record["source_global_step"]},
        )


class ArcCachedSolverAgentLoop(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        extra = kwargs["extra_info"]
        record = load_solver_trajectory(extra["rollout_cache_path"], extra["rollout_cache_sha256"])
        if (record["task_id"] != extra["task_id"]
                or record["source_global_step"] != extra["rollout_source_step"]):
            raise ValueError("solver trajectory provenance mismatch")
        index = int(extra["response_index"])
        if len(record["responses"]) != int(extra["solver_samples"]) or not 0 <= index < len(record["responses"]):
            raise ValueError("solver trajectory sample count mismatch")

        messages = list(kwargs["raw_prompt"])
        multi_modal_data = await self.process_multi_modal_info(messages)
        images, videos, audios = (multi_modal_data.get(key) for key in ("images", "videos", "audios"))
        mm_processor_kwargs = self._get_mm_processor_kwargs(audios)
        prompt_ids = await self.apply_chat_template(
            messages, images=images, videos=videos, audios=audios,
            mm_processor_kwargs=mm_processor_kwargs,
        )
        response = record["responses"][index]
        if prompt_ids != record["prompt_ids"]:
            raise ValueError("cached solver prompt does not match the training prompt")
        if (len(prompt_ids) > self.data_config.max_prompt_length
                or len(response["response_ids"]) > self.data_config.max_response_length):
            raise ValueError("solver trajectory exceeds training sequence limits")
        return AgentLoopOutput(
            prompt_ids=prompt_ids, response_ids=response["response_ids"],
            response_mask=response["response_mask"], response_logprobs=response["rollout_log_probs"],
            multi_modal_data=multi_modal_data, mm_processor_kwargs=mm_processor_kwargs,
            num_turns=2, metrics=AgentLoopMetrics(),
            extra_fields={"turn_scores": [], "tool_rewards": [],
                          "min_global_steps": record["source_global_step"],
                          "max_global_steps": record["source_global_step"]},
        )
