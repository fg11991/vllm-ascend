# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from functools import wraps

from vllm.exceptions import VLLMValidationError
from vllm.logger import logger

from vllm_ascend.scene_aware_verification import (
    EXPECTED_VERIFY_TOKENS,
    REASONING_VERIFY_TOKENS,
    read_scenario_verification_config,
    verification_error,
)


def _record_disposition(owner, disposition: str) -> None:
    counts = getattr(owner, "_scenario_verification_dispositions", None)
    if counts is None:
        counts = owner._scenario_verification_dispositions = Counter()
    counts[disposition] += 1
    logger.debug("Scenario verification request dispositions: %s", dict(counts))
    if disposition in ("ignored", "clamped"):
        logger.warning_once("Scenario verification request budget %s", disposition)


def _resolve_budget(owner, config, extra_args, max_width, parameter=EXPECTED_VERIFY_TOKENS):
    present = extra_args is not None and parameter in extra_args
    resolve = config.resolve if parameter == EXPECTED_VERIFY_TOKENS else config.resolve_reasoning
    try:
        budget = resolve(extra_args, max_width)
    except VLLMValidationError:
        _record_disposition(owner, "rejected")
        raise
    if present and budget is None:
        _record_disposition(owner, "ignored")
    elif not present and budget is not None:
        _record_disposition(owner, "defaulted")
    elif present and budget != extra_args[parameter]:
        _record_disposition(owner, "clamped")
    return budget


def _adapt_http_request(serving, request):
    key = EXPECTED_VERIFY_TOKENS
    reasoning_key = REASONING_VERIFY_TOKENS
    raw = request.model_extra or {}
    xargs = request.vllm_xargs or {}
    vllm_config = serving.engine_client.vllm_config
    config = read_scenario_verification_config(vllm_config)
    has_budget = key in raw
    has_internal_budget = key in xargs
    if reasoning_key in xargs:
        _record_disposition(serving, "rejected")
        raise verification_error("Use the top-level reasoning_verify_tokens field instead of vllm_xargs", reasoning_key)
    if reasoning_key in raw and not config.enable_reasoning_phase:
        _resolve_budget(serving, config, raw, 0, reasoning_key)

    if config.enabled:
        if has_internal_budget:
            _record_disposition(serving, "rejected")
            raise verification_error("Use the top-level expected_verify_tokens field instead of vllm_xargs")
        if getattr(request, "use_beam_search", False):
            for parameter in (key, reasoning_key):
                if parameter in raw:
                    _record_disposition(serving, "rejected")
                    raise verification_error(f"{parameter} is incompatible with beam search", parameter)
            return request
        max_width = vllm_config.speculative_config.num_speculative_tokens + 1
        budget = _resolve_budget(serving, config, raw, max_width)
        reasoning_budget = _resolve_budget(serving, config, raw, max_width, reasoning_key)
        xargs = {**xargs, key: budget}
        if reasoning_budget is not None:
            xargs[reasoning_key] = reasoning_budget
    elif has_budget or has_internal_budget:
        _record_disposition(serving, "ignored")
        xargs = {name: value for name, value in xargs.items() if name != key}
    else:
        return request

    adapted = request.model_copy(update={"vllm_xargs": xargs or None})
    for parameter in (key, reasoning_key):
        if parameter in raw:
            adapted.model_extra.pop(parameter)
    return adapted


def _wrap_serving_method(serving_cls, method_name) -> None:
    original = getattr(serving_cls, method_name)
    if getattr(original, "_ascend_scenario_verification", False):
        return

    @wraps(original)
    async def create(self, request, raw_request=None):
        try:
            request = _adapt_http_request(self, request)
        except VLLMValidationError as exc:
            return self.create_error_response(exc, param=exc.parameter)
        return await original(self, request, raw_request)

    create._ascend_scenario_verification = True
    setattr(serving_cls, method_name, create)


def install_http_request_adapters() -> None:
    # Imports are delayed until the platform registers CLI or API server hooks.
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses

    _wrap_serving_method(OpenAIServingChat, "_create_chat_completion")
    _wrap_serving_method(OpenAIServingCompletion, "_create_completion")
    _wrap_serving_method(OpenAIServingResponses, "_create_responses")


def install_input_processor_adapter() -> None:
    # InputProcessor imports the active platform through vLLM's plugin loader.
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine.input_processor import InputProcessor

    original = InputProcessor._validate_params
    if getattr(original, "_ascend_scenario_verification", False):
        return

    @wraps(original)
    def validate(self, params, supported_tasks):
        if isinstance(params, SamplingParams):
            config = read_scenario_verification_config(self.vllm_config)
            spec = self.vllm_config.speculative_config
            max_width = spec.num_speculative_tokens + 1 if config.enabled else 0
            _resolve_budget(self, config, params.extra_args, max_width)
            _resolve_budget(self, config, params.extra_args, max_width, REASONING_VERIFY_TOKENS)
        return original(self, params, supported_tasks)

    validate._ascend_scenario_verification = True
    InputProcessor._validate_params = validate
