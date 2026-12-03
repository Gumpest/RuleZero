"""Token-in/token-out adapter for the rollout servers owned by verl."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from uuid import uuid4

from PIL import Image

from .arc import _arc_agi_preprocessor


@dataclass(frozen=True)
class Sampling:
    temperature: float
    max_tokens: int
    top_p: float = 0.95
    n: int = 1


def solver_messages(task, image_patch_size=16):
    """Build exactly the raw_prompt consumed by the standard training agent."""
    from types import SimpleNamespace

    from verl.utils.dataset.rl_dataset import RLHFDataset

    preprocessor = _arc_agi_preprocessor()
    row = {"prompt": [{"role": "user", "content": preprocessor.build_prompt(task)}],
           "images": preprocessor.build_images(task)}
    builder = SimpleNamespace(image_key="images", video_key="videos", audio_key="audios", processor=True)
    return RLHFDataset._build_messages(builder, row, "prompt")


def _clone_messages_with_detached_images(messages):
    """Give one request its own fully-loaded PIL images.

    RLHFDataset builds image blocks with lazy ``Image.open`` objects. A score
    task submits the same messages to several worker threads, and concurrent
    reads of one lazy PNG decoder can corrupt its internal state. Copying on
    the event-loop thread both completes the lazy read serially and detaches
    every request from the original decoder.
    """
    cloned_messages = []
    for message in messages:
        cloned_message = dict(message)
        content = message.get("content")
        if isinstance(content, list):
            cloned_content = []
            for item in content:
                if not isinstance(item, dict):
                    cloned_content.append(item)
                    continue
                cloned_item = dict(item)
                image = item.get("image")
                if item.get("type") == "image" and isinstance(image, Image.Image):
                    image.load()
                    cloned_item["image"] = image.copy()
                cloned_content.append(cloned_item)
            cloned_message["content"] = cloned_content
        cloned_messages.append(cloned_message)
    return cloned_messages


class VerlClient:
    def __init__(self, server, tokenizer, processor, data_config, concurrency=16):
        self.server = server
        self.tokenizer = tokenizer
        self.processor = processor
        self.data_config = data_config
        self.gate = asyncio.Semaphore(concurrency)

    async def prepare(self, messages, enable_thinking=None):
        isolated_messages = _clone_messages_with_detached_images(messages)
        return await asyncio.to_thread(self._prepare, isolated_messages, enable_thinking)

    def _prepare(self, messages, enable_thinking):
        # These are the same helpers used by SingleTurnAgentLoop. Images stay as
        # request-local PIL objects; there is no HTTP serialization or second
        # resize path.
        from verl.utils.dataset.rl_dataset import RLHFDataset
        from verl.utils.tokenizer import build_multimodal_processor_inputs, normalize_token_ids
        from verl.utils.tokenizer.chat_template import apply_chat_template

        kwargs = dict(self.data_config.get("apply_chat_template_kwargs", {}))
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        mm_kwargs = dict(self.data_config.get("mm_processor_kwargs", {}))
        images, videos, audios = RLHFDataset._process_multi_modal_info(
            messages, image_patch_size=self.processor.image_processor.patch_size, config=self.data_config
        )
        text = apply_chat_template(
            self.processor, messages, tokenize=False, add_generation_prompt=True, **kwargs
        )
        inputs = build_multimodal_processor_inputs(
            self.processor, text=[text], images=images, videos=videos, audio=audios,
            mm_processor_kwargs=mm_kwargs,
        )
        ids = normalize_token_ids(inputs["input_ids"])
        if len(ids) > self.data_config.max_prompt_length:
            raise ValueError(f"prompt has {len(ids)} tokens; limit is {self.data_config.max_prompt_length}")
        return dict(prompt_ids=ids, image_data=images, video_data=videos, audio_data=audios,
                    mm_processor_kwargs=mm_kwargs)

    async def _complete(self, messages, sampling: Sampling, seed=None, enable_thinking=None, with_trajectory=False):
        async def one(index):
            async with self.gate:
                request = await self.prepare(messages, enable_thinking)
                params = {"temperature": sampling.temperature, "top_p": sampling.top_p,
                          "top_k": -1, "max_tokens": sampling.max_tokens}
                if with_trajectory:
                    params["logprobs"] = True
                if seed is not None:
                    params["seed"] = seed + index
                output = await self.server.generate(
                    request_id=uuid4().hex, sampling_params=params, **request
                )
                if output.stop_reason == "aborted":
                    raise RuntimeError("verl aborted the generation request")
                text = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
                if not with_trajectory:
                    return text
                if not output.token_ids:
                    raise RuntimeError("solver rollout returned no response tokens")
                if (output.log_probs is None or len(output.log_probs) != len(output.token_ids)
                        or not all(math.isfinite(value) for value in output.log_probs)):
                    raise RuntimeError("solver rollout did not return one log-prob per response token")
                return {
                    "text": text,
                    "prompt_ids": [int(value) for value in request["prompt_ids"]],
                    "response_ids": [int(value) for value in output.token_ids],
                    "response_mask": [1] * len(output.token_ids),
                    "rollout_log_probs": [float(value) for value in output.log_probs],
                    "stop_reason": output.stop_reason,
                    "source_global_step": output.extra_fields.get("global_steps"),
                }

        return await asyncio.gather(*(one(i) for i in range(sampling.n)))

    async def complete(self, messages, sampling: Sampling, seed=None, enable_thinking=None):
        return await self._complete(messages, sampling, seed, enable_thinking, with_trajectory=False)

    async def complete_with_trajectories(self, messages, sampling: Sampling, seed=None, enable_thinking=None):
        """Return exact server tokens and behavior log-probs for on-policy reuse."""
        return await self._complete(messages, sampling, seed, enable_thinking, with_trajectory=True)
