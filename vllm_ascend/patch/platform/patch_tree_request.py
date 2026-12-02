# SPDX-License-Identifier: Apache-2.0
import os
from functools import wraps

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.input_processor import InputProcessor

from vllm_ascend.attention.tree_spec import tree_spec_enabled


def _validate_tree_temperature(params) -> None:
    if not isinstance(params, SamplingParams) or params.temperature <= 0:
        return
    if os.getenv("VLLM_ASCEND_ENABLE_TREE_SAMPLING") != "1":
        raise VLLMValidationError(
            "Tree verification currently supports only temperature 0.",
            parameter="temperature",
            value=params.temperature,
        )
    if (
        params.presence_penalty != 0
        or params.frequency_penalty != 0
        or params.repetition_penalty != 1
        or params.min_tokens
        or params.bad_words
        or params.allowed_token_ids
        or params.logit_bias
        or params.min_p
        or params.top_k > 0
        or params.logprobs is not None
        or params.prompt_logprobs is not None
        or params.logprob_token_ids is not None
        or params.structured_outputs is not None
        or params.thinking_token_budget is not None
        or params.extra_args
    ):
        raise VLLMValidationError(
            "Stochastic tree verification supports temperature and top-p without other logits processors or logprobs.",
            parameter="temperature",
            value=params.temperature,
        )


def install_tree_temperature_guard() -> None:
    original_init = InputProcessor.__init__
    if getattr(original_init, "_ascend_tree_temperature_guard", False):
        return

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if not tree_spec_enabled(self.vllm_config):
            return

        original_validate_params = self._validate_params
        original_assign_request_id = self.assign_request_id

        @wraps(original_validate_params)
        def validate_params(params, supported_tasks):
            # v0.30 validates each streaming chunk through this entry point.
            _validate_tree_temperature(params)
            return original_validate_params(params, supported_tasks)

        @wraps(original_assign_request_id)
        def assign_request_id(request):
            # Prebuilt EngineCoreRequests skip input validation in vLLM 0.30.
            _validate_tree_temperature(request.sampling_params)
            return original_assign_request_id(request)

        self._validate_params = validate_params
        self.assign_request_id = assign_request_id

    init._ascend_tree_temperature_guard = True
    InputProcessor.__init__ = init
