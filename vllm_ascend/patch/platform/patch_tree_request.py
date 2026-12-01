# SPDX-License-Identifier: Apache-2.0
from functools import wraps

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.input_processor import InputProcessor

from vllm_ascend.attention.tree_spec import tree_spec_enabled


def _validate_tree_temperature(params) -> None:
    if isinstance(params, SamplingParams) and params.temperature > 0:
        raise VLLMValidationError(
            "Tree verification currently supports only temperature 0.",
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
