# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.serve.exception_handling.error_response import create_error_response
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.input_processor import InputProcessor

from vllm_ascend.patch.platform.patch_scene_aware_verification import (
    _adapt_http_request,
    _wrap_serving_method,
    install_input_processor_adapter,
)
from vllm_ascend.scene_aware_verification import (
    REASONING_VERIFY_TOKENS,
    ScenarioVerificationConfig,
    read_scenario_verification_config,
)
from vllm_ascend.worker.v2.spec_decode.verification_config import validate_scenario_verification_config

REQUESTS = [
    (ChatCompletionRequest, {"messages": [{"role": "user", "content": "Hello"}]}),
    (CompletionRequest, {"prompt": "Hello"}),
    (ResponsesRequest, {"input": "Hello"}),
]
KEY = "expected_verify_tokens"


def engine_config(k=7, *, enabled=True, **fields):
    return SimpleNamespace(
        additional_config={"scenario_verification_config": {"enabled": enabled, **fields}},
        speculative_config=SimpleNamespace(num_speculative_tokens=k) if k else None,
    )


def serving(config):
    return SimpleNamespace(engine_client=SimpleNamespace(vllm_config=config))


@pytest.mark.parametrize("request_cls, data", REQUESTS)
def test_http_transport_passes_the_request_budget_into_sampling_params(request_cls, data):
    request = request_cls.model_validate({**data, KEY: 10, "vllm_xargs": {"keep": "yes"}})
    owner = serving(engine_config())
    adapted = _adapt_http_request(owner, request)
    assert adapted.to_sampling_params(64, {}).extra_args == {KEY: 8, "keep": "yes"}
    assert request.model_extra[KEY] == 10
    assert request.vllm_xargs == {"keep": "yes"}
    assert owner._scenario_verification_dispositions == {"clamped": 1}


@pytest.mark.parametrize("request_cls, data", REQUESTS)
@pytest.mark.parametrize("final_width", (None, 7))
def test_http_transports_reasoning_width_and_final_default(request_cls, data, final_width):
    caps = {REASONING_VERIFY_TOKENS: 10}
    if final_width is not None:
        caps[KEY] = final_width
    request = request_cls.model_validate({**data, **caps, "vllm_xargs": {"keep": "yes"}})
    owner = serving(engine_config(enable_reasoning_phase=True, default_verify_tokens=6))
    adapted = _adapt_http_request(owner, request)
    assert adapted.to_sampling_params(64, {}).extra_args == {
        KEY: final_width if final_width is not None else 6,
        REASONING_VERIFY_TOKENS: 8,
        "keep": "yes",
    }
    assert request.model_extra == caps and adapted.model_extra == {}
    assert request.vllm_xargs == {"keep": "yes"}


@pytest.mark.parametrize("request_cls, data", REQUESTS)
@pytest.mark.parametrize("enabled", (True, False))
def test_http_requires_reasoning_phase_opt_in(request_cls, data, enabled):
    request = request_cls.model_validate({**data, REASONING_VERIFY_TOKENS: 5})
    with pytest.raises(VLLMValidationError, match="enable_reasoning_phase") as exc:
        _adapt_http_request(serving(engine_config(7 if enabled else 0, enabled=enabled)), request)
    assert exc.value.parameter == REASONING_VERIFY_TOKENS


@pytest.mark.parametrize("request_cls, data", REQUESTS)
def test_http_disable_removes_both_budgets_without_a_speculator(request_cls, data):
    request = request_cls.model_validate({**data, KEY: None, "vllm_xargs": {KEY: 2, "keep": "yes"}})
    owner = serving(engine_config(0, enabled=False))
    adapted = _adapt_http_request(owner, request)
    assert KEY not in adapted.model_extra
    assert adapted.to_sampling_params(64, {}).extra_args == {"keep": "yes"}
    assert owner._scenario_verification_dispositions == {"ignored": 1}


@pytest.mark.parametrize("request_cls, data", REQUESTS)
@pytest.mark.parametrize("parameter", (KEY, REASONING_VERIFY_TOKENS))
@pytest.mark.parametrize(
    "value",
    (None, True, 5.0, "5", 0, 9, "nested", "both"),
)
def test_http_rejects_before_the_inner_method(request_cls, data, parameter, value):
    class Serving:
        engine_client = SimpleNamespace(
            vllm_config=engine_config(strict_request_validation=True, enable_reasoning_phase=True)
        )
        create_error_response = staticmethod(create_error_response)

        async def create(self, request, raw_request=None):
            pytest.fail("Invalid request reached the serving implementation")

    _wrap_serving_method(Serving, "create")
    wrapped = Serving.create
    _wrap_serving_method(Serving, "create")
    assert Serving.create is wrapped
    body = {parameter: value}
    if value == "nested":
        body = {"vllm_xargs": {parameter: 4}}
    elif value == "both":
        body = {parameter: 3, "vllm_xargs": {parameter: 4}}
    request = request_cls.model_validate({**data, **body})
    response = asyncio.run(Serving().create(request))
    assert response.error.code == 400
    assert response.error.param == parameter


@pytest.mark.parametrize("request_cls, data", REQUESTS[:2])
def test_beam_search_keeps_its_existing_default_path(request_cls, data):
    owner = serving(engine_config(default_verify_tokens=3, enable_reasoning_phase=True))
    request = request_cls.model_validate({**data, "use_beam_search": True})
    assert _adapt_http_request(owner, request) is request
    for parameter in (KEY, REASONING_VERIFY_TOKENS):
        with pytest.raises(VLLMValidationError, match="beam search") as exc:
            _adapt_http_request(owner, request_cls.model_validate({**data, "use_beam_search": True, parameter: 2}))
        assert exc.value.parameter == parameter


def test_responses_preserves_continuation_and_delivery_options():
    owner = serving(engine_config(default_verify_tokens=5))
    request = ResponsesRequest.model_validate(
        {"input": "continue", "background": True, "stream": True, "previous_response_id": "resp_existing"}
    )
    adapted = _adapt_http_request(owner, request)
    assert adapted.background and adapted.stream
    assert adapted.previous_response_id == "resp_existing"
    assert adapted.to_sampling_params(64).extra_args == {KEY: 5}
    assert owner._scenario_verification_dispositions == {"defaulted": 1}


def test_offline_validation_uses_the_bound_engine_without_mutating_params(monkeypatch):
    validated = []

    def validate(self, params, supported_tasks):
        validated.append(params)

    monkeypatch.setattr(InputProcessor, "_validate_params", validate)
    install_input_processor_adapter()
    wrapped = InputProcessor._validate_params
    install_input_processor_adapter()
    assert InputProcessor._validate_params is wrapped

    def processor(k, strict, **fields):
        instance = object.__new__(InputProcessor)
        instance.vllm_config = engine_config(k, strict_request_validation=strict, **fields)
        return instance

    params = SamplingParams(extra_args={KEY: 7})
    processor(7, True)._validate_params(params, ("generate",))
    small = processor(5, False)
    small._validate_params(params, ("generate",))
    with pytest.raises(VLLMValidationError, match="<= 6"):
        processor(5, True)._validate_params(params, ("generate",))
    assert validated == [params, params]
    assert params.extra_args == {KEY: 7}
    assert small._scenario_verification_dispositions == {"clamped": 1}

    params = SamplingParams(extra_args={REASONING_VERIFY_TOKENS: 7})
    relaxed = processor(5, False, enable_reasoning_phase=True)
    relaxed._validate_params(params, ("generate",))
    scenario = read_scenario_verification_config(relaxed.vllm_config)
    assert scenario.resolve_reasoning(params.extra_args, 6) == 6
    assert scenario.resolve_reasoning({}, 6) is None
    assert params.extra_args == {REASONING_VERIFY_TOKENS: 7}
    with pytest.raises(VLLMValidationError, match="<= 6") as exc:
        processor(5, True, enable_reasoning_phase=True)._validate_params(params, ("generate",))
    assert exc.value.parameter == REASONING_VERIFY_TOKENS
    with pytest.raises(VLLMValidationError, match="enable_reasoning_phase") as exc:
        processor(7, False)._validate_params(params, ("generate",))
    assert exc.value.parameter == REASONING_VERIFY_TOKENS


def test_reasoning_phase_flag_requires_scenario_enabled_and_strict_bool():
    with pytest.raises(ValidationError, match="requires enabled=true"):
        ScenarioVerificationConfig(enable_reasoning_phase=True)
    with pytest.raises(ValidationError, match="enable_reasoning_phase"):
        ScenarioVerificationConfig(enabled=True, enable_reasoning_phase="true")


@pytest.mark.parametrize(
    "method, async_scheduling, parser, skip_tokenizer_init, error",
    (
        ("mtp", True, "qwen3", False, "DSpark and async scheduling"),
        ("dspark", False, "qwen3", False, "DSpark and async scheduling"),
        ("dspark", True, "deepseek_v4", False, "reasoning-parser qwen3"),
        ("dspark", True, "qwen3", True, "initialized tokenizer"),
    ),
)
def test_reasoning_phase_rejects_incompatible_engine(method, async_scheduling, parser, skip_tokenizer_init, error):
    config = SimpleNamespace(
        use_v2_model_runner=True,
        speculative_config=SimpleNamespace(method=method),
        parallel_config=SimpleNamespace(),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        structured_outputs_config=SimpleNamespace(reasoning_parser=parser),
        model_config=SimpleNamespace(skip_tokenizer_init=skip_tokenizer_init),
    )
    scenario = ScenarioVerificationConfig(enabled=True, enable_reasoning_phase=True)
    ascend = SimpleNamespace(scenario_verification_config=scenario)
    with pytest.raises(ValueError, match=error):
        validate_scenario_verification_config(config, ascend)
