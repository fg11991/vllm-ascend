# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from vllm_ascend.core.dspark_phase_scheduler import DSparkPhaseAsyncScheduler
from vllm_ascend.scene_aware_verification import (
    EXPECTED_VERIFY_TOKENS,
    REASONING_VERIFY_TOKENS,
    ScenarioVerificationConfig,
)

_END = 9


class _ReasoningParser:
    def __init__(self, tokenizer, chat_template_kwargs=None):
        self.enabled = (chat_template_kwargs or {}).get("enable_thinking", True)

    def is_reasoning_end(self, prompt):
        return not self.enabled or prompt[-1] == _END


def _scheduler():
    scheduler = object.__new__(DSparkPhaseAsyncScheduler)
    scheduler.scenario_config = ScenarioVerificationConfig(enabled=True, enable_reasoning_phase=True)
    scheduler.num_spec_tokens = 7
    scheduler.reasoning_end_ids = frozenset({_END})
    scheduler.structured_output_manager = SimpleNamespace(reasoner_cls=_ReasoningParser, tokenizer=None)
    return scheduler


def _request(req_id, drafts, reasoning=None, final=None, prompt=None, **kwargs):
    prompt = [0] if prompt is None else prompt
    extra_args = {}
    if reasoning is not None:
        extra_args[REASONING_VERIFY_TOKENS] = reasoning
    if final is not None:
        extra_args[EXPECTED_VERIFY_TOKENS] = final
    return SimpleNamespace(
        request_id=req_id,
        spec_token_ids=drafts,
        prompt_token_ids=prompt,
        num_prompt_tokens=len(prompt),
        output_token_ids=[],
        num_preemptions=0,
        sampling_params=SimpleNamespace(extra_args=extra_args),
        _dspark_reasoning_parser_kwargs={"chat_template_kwargs": kwargs},
    )


@pytest.mark.parametrize("reasoning, final", [(5, 8), (8, 5), (5, 5), (1, 8), (8, 1), (5, None)])
def test_request_cap_tracks_committed_reasoning_transition(monkeypatch, reasoning, final):
    shared_drafts = [-1] * 7
    phase = _request("phase", shared_drafts, reasoning=reasoning, final=final)
    scalar = _request("scalar", shared_drafts, final=5)
    skipped = _request("skipped", shared_drafts, reasoning=reasoning, final=final)
    scheduler = _scheduler()
    scheduler.running = [phase, scalar, skipped]

    def schedule(self, throttle_prefills):
        drafts = {req.request_id: req.spec_token_ids for req in (phase, scalar) if req.spec_token_ids}
        for req in (phase, scalar):
            req.spec_token_ids = shared_drafts
        return SimpleNamespace(scheduled_spec_decode_tokens=drafts, num_scheduled_tokens={"phase": 1, "scalar": 1})

    monkeypatch.setattr(AsyncScheduler, "schedule", schedule)
    first = scheduler.schedule().scheduled_spec_decode_tokens
    assert len(first.get("phase", ())) == reasoning - 1
    assert first["scalar"] is shared_drafts
    assert skipped.spec_token_ids is shared_drafts

    phase.output_token_ids.extend([1, _END, 2])
    second = scheduler.schedule().scheduled_spec_decode_tokens
    assert len(second.get("phase", ())) == (final or 8) - 1
    assert len(first.get("phase", ())) == reasoning - 1
    assert len(shared_drafts) == 7


def test_uses_prompt_and_template_kwargs_and_ignores_unverified_marker():
    drafts = [3, _END, 4, 5, 6, 7, 8]
    scheduler = _scheduler()
    assert scheduler._verify_width(_request("thinking", drafts, 5, 8)) == 4
    assert scheduler._verify_width(_request("prompt_already_ended", drafts, 5, 8, prompt=[_END])) == 7
    assert scheduler._verify_width(_request("direct", drafts, 5, 8, enable_thinking=False)) == 7


def test_does_not_restore_anchor_only_drafts_after_preemption(monkeypatch):
    request = _request("preempted", [-1] * 7, reasoning=1, final=8)
    scheduler = _scheduler()
    scheduler.running = [request]

    def preempt(self, throttle_prefills):
        assert request.spec_token_ids == []
        request.num_preemptions += 1
        self.running.clear()
        return SimpleNamespace(scheduled_spec_decode_tokens={}, num_scheduled_tokens={})

    monkeypatch.setattr(AsyncScheduler, "schedule", preempt)
    scheduler.schedule()
    assert request.spec_token_ids == []
