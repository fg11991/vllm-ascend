# SPDX-License-Identifier: Apache-2.0

import logging
from dataclasses import dataclass

from vllm.logger import logger
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request

from vllm_ascend.scene_aware_verification import REASONING_VERIFY_TOKENS, read_scenario_verification_config


@dataclass
class _ReasoningPhase:
    params: SamplingParams
    prompt_len: int
    reasoning_width: int
    final_width: int
    ended: bool
    checked_tokens: int = 0


class DSparkPhaseAsyncScheduler(AsyncScheduler):
    """Apply request-local widths to draft candidates before scheduling."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scenario_config = read_scenario_verification_config(self.vllm_config)
        manager = self.structured_output_manager
        parser = manager.reasoner_cls(tokenizer=manager.tokenizer)
        self.reasoning_end_ids = getattr(parser, "reasoning_end_token_ids", frozenset())
        if not self.reasoning_end_ids:
            raise ValueError("Scenario reasoning phase verification requires a tokenizer with Qwen3 reasoning-end IDs.")

    def _verify_width(self, request: Request) -> int | None:
        params = request.sampling_params
        if params is None or not params.extra_args or REASONING_VERIFY_TOKENS not in params.extra_args:
            return None

        phase = getattr(request, "_dspark_reasoning_phase", None)
        output = request.output_token_ids
        if (
            phase is None
            or phase.params is not params
            or phase.prompt_len != request.num_prompt_tokens
            or phase.checked_tokens > len(output)
        ):
            max_width = self.num_spec_tokens + 1
            reasoning = self.scenario_config.resolve_reasoning(params.extra_args, max_width)
            final = self.scenario_config.resolve(params.extra_args, max_width)
            assert reasoning is not None and final is not None
            ended = reasoning == final or request.prompt_token_ids is None
            if not ended:
                manager = self.structured_output_manager
                parser = manager.reasoner_cls(
                    tokenizer=manager.tokenizer,
                    **getattr(request, "_dspark_reasoning_parser_kwargs", {}),
                )
                ended = parser.is_reasoning_end(request.prompt_token_ids)
            phase = _ReasoningPhase(params, request.num_prompt_tokens, reasoning - 1, final - 1, ended)
            request._dspark_reasoning_phase = phase

        if not phase.ended:
            phase.ended = any(token in self.reasoning_end_ids for token in output[phase.checked_tokens :])
        phase.checked_tokens = len(output)
        return phase.final_width if phase.ended else phase.reasoning_width

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        shortened: list[tuple[Request, list[int], list[int], int]] = []
        trace_ids = set() if logger.isEnabledFor(logging.DEBUG) else None
        try:
            for request in self.running:
                original = request.spec_token_ids
                if not original:
                    continue
                width = self._verify_width(request)
                if width is None:
                    continue
                if trace_ids is not None:
                    trace_ids.add(request.request_id)
                if len(original) > width:
                    # AsyncScheduler shares its placeholder list across requests.
                    capped = original[:width]
                    request.spec_token_ids = capped
                    shortened.append((request, original, capped, request.num_preemptions))
            output = super().schedule(throttle_prefills)
        finally:
            for request, original, capped, preemptions in shortened:
                if request.spec_token_ids is capped and request.num_preemptions == preemptions:
                    # An unscheduled request can use a wider prefix later. A preempted
                    # request has lost its draft, even if its cap left an empty list.
                    request.spec_token_ids = original

        if trace_ids:
            widths = {
                req_id: len(output.scheduled_spec_decode_tokens.get(req_id, ()))
                for req_id in output.num_scheduled_tokens
                if req_id in trace_ids
            }
            if widths:
                logger.debug("DSPARK-PHASE-VERIFY step=%d scheduled=%s", self.current_step, widths)
        return output
