# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from vllm_ascend.core.dspark_phase_scheduler import DSparkPhaseAsyncScheduler
from vllm_ascend.worker.v2.spec_decode.dspark.av_config import phase_verify_widths

_END = 9


class _ReasoningParser:
    def __init__(self, tokenizer, chat_template_kwargs=None):
        self.enabled = (chat_template_kwargs or {}).get("enable_thinking", True)

    def is_reasoning_end(self, prompt):
        return not self.enabled or prompt[-1] == _END


def _scheduler(reasoning_width=5, answer_width=7):
    scheduler = object.__new__(DSparkPhaseAsyncScheduler)
    scheduler.reasoning_width = reasoning_width
    scheduler.answer_width = answer_width
    scheduler.reasoning_end_ids = frozenset({_END})
    scheduler.structured_output_manager = SimpleNamespace(reasoner_cls=_ReasoningParser, tokenizer=None)
    scheduler.trace_phase_verify = False
    return scheduler


def _request(req_id, drafts, prompt=None, **kwargs):
    prompt = [0] if prompt is None else prompt
    return SimpleNamespace(
        request_id=req_id,
        spec_token_ids=drafts,
        prompt_token_ids=prompt,
        num_prompt_tokens=len(prompt),
        output_token_ids=[],
        _dspark_reasoning_parser_kwargs={"chat_template_kwargs": kwargs},
    )


@pytest.mark.parametrize("reasoning_width", [4, 5])
def test_caps_each_request_from_committed_output_and_preserves_skipped_drafts(monkeypatch, reasoning_width):
    shared_drafts = [-1] * 7
    reasoning = _request("reasoning", shared_drafts)
    answering = _request("answering", shared_drafts, prompt=[_END])
    skipped = _request("skipped", shared_drafts)
    scheduler = _scheduler(reasoning_width=reasoning_width)
    scheduler.running = [reasoning, answering, skipped]

    def schedule(self, throttle_prefills):
        drafts = {req.request_id: req.spec_token_ids for req in (reasoning, answering)}
        for req in (reasoning, answering):
            req.spec_token_ids = shared_drafts
        return SimpleNamespace(scheduled_spec_decode_tokens=drafts)

    monkeypatch.setattr(AsyncScheduler, "schedule", schedule)
    first = scheduler.schedule()
    assert {key: len(drafts) for key, drafts in first.scheduled_spec_decode_tokens.items()} == {
        "reasoning": reasoning_width,
        "answering": 7,
    }
    assert skipped.spec_token_ids is shared_drafts
    assert len(shared_drafts) == 7

    reasoning.output_token_ids.extend([1, _END, 2])
    second = scheduler.schedule()
    assert len(second.scheduled_spec_decode_tokens["reasoning"]) == 7


def test_phase_uses_template_kwargs_and_ignores_unverified_end_marker():
    drafts = [3, _END, 4, 5, 6, 7, 8]
    scheduler = _scheduler()
    assert scheduler._verify_width(_request("reasoning", drafts)) == 5
    assert scheduler._verify_width(_request("no_thinking", drafts, enable_thinking=False)) == 7


@pytest.mark.parametrize("width", [4, 5, 7])
def test_equal_widths_do_not_need_a_parser(width):
    scheduler = _scheduler(width, width)
    scheduler.structured_output_manager = None
    assert scheduler._verify_width(_request("fixed", [-1] * 7)) == width


def test_mixed_widths_require_a_reasoning_end_marker(monkeypatch):
    def init(self):
        self.vllm_config = SimpleNamespace(additional_config={"dspark_phase_verify": "4/7"})
        self.structured_output_manager = SimpleNamespace(reasoner_cls=_ReasoningParser, tokenizer=None)

    monkeypatch.setattr(AsyncScheduler, "__init__", init)
    with pytest.raises(ValueError, match="Qwen3 reasoning-end IDs"):
        DSparkPhaseAsyncScheduler()


@pytest.mark.parametrize(
    "mode, widths", [("4/4", (4, 4)), ("4/7", (4, 7)), ("5/5", (5, 5)), ("5/7", (5, 7)), ("7/7", (7, 7))]
)
def test_phase_verify_widths_accept_supported_policies(mode, widths):
    assert phase_verify_widths(SimpleNamespace(additional_config={"dspark_phase_verify": mode})) == widths
