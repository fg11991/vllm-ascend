# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from vllm.logger import logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request

from vllm_ascend.worker.v2.spec_decode.dspark.av_config import phase_verify_widths


@dataclass
class _ReasoningPhase:
    prompt_len: int
    ended: bool
    checked_tokens: int = 0


class DSparkPhaseAsyncScheduler(AsyncScheduler):
    """Limit draft verification using the latest committed output tokens."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        widths = phase_verify_widths(self.vllm_config)
        assert widths is not None
        self.reasoning_width, self.answer_width = widths
        self.trace_phase_verify = self.vllm_config.additional_config.get("dspark_phase_verify_trace", False)
        self.reasoning_end_ids: frozenset[int] = frozenset()
        if self.reasoning_width != self.answer_width:
            manager = self.structured_output_manager
            parser = manager.reasoner_cls(tokenizer=manager.tokenizer)
            self.reasoning_end_ids = getattr(parser, "reasoning_end_token_ids", frozenset())
            if not self.reasoning_end_ids:
                raise ValueError("Mixed dspark_phase_verify widths require a tokenizer with Qwen3 reasoning-end IDs.")

    def _verify_width(self, request: Request) -> int:
        if self.reasoning_width == self.answer_width or request.prompt_token_ids is None:
            return self.answer_width

        phase = getattr(request, "_dspark_reasoning_phase", None)
        output = request.output_token_ids
        if phase is None or phase.prompt_len != request.num_prompt_tokens or phase.checked_tokens > len(output):
            manager = self.structured_output_manager
            parser = manager.reasoner_cls(
                tokenizer=manager.tokenizer,
                **getattr(request, "_dspark_reasoning_parser_kwargs", {}),
            )
            phase = _ReasoningPhase(
                request.num_prompt_tokens,
                parser.is_reasoning_end(request.prompt_token_ids),
            )
            request._dspark_reasoning_phase = phase

        if not phase.ended:
            phase.ended = any(token in self.reasoning_end_ids for token in output[phase.checked_tokens :])
        phase.checked_tokens = len(output)
        return self.answer_width if phase.ended else self.reasoning_width

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        shortened: list[tuple[Request, list[int], list[int]]] = []
        try:
            for request in self.running:
                original = request.spec_token_ids
                if not original:
                    continue
                width = self._verify_width(request)
                if len(original) > width:
                    # The async scheduler shares the placeholder list across requests.
                    capped = original[:width]
                    request.spec_token_ids = capped
                    shortened.append((request, original, capped))
            output = super().schedule(throttle_prefills)
        finally:
            for request, original, capped in shortened:
                if request.spec_token_ids is capped:
                    # Requests skipped this step still own their full draft for later.
                    request.spec_token_ids = original

        if self.trace_phase_verify and output.scheduled_spec_decode_tokens:
            logger.info(
                "DSPARK-PHASE-VERIFY step=%d scheduled=%s",
                self.current_step,
                {request_id: len(tokens) for request_id, tokens in output.scheduled_spec_decode_tokens.items()},
            )
        return output
