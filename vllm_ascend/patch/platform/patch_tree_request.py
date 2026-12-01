# SPDX-License-Identifier: Apache-2.0
from functools import wraps

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.input_processor import InputProcessor

from vllm_ascend.attention.tree_spec import tree_spec_enabled


def install_tree_temperature_guard() -> None:
    original_validate_params = InputProcessor._validate_params
    if getattr(original_validate_params, "_ascend_tree_temperature_guard", False):
        return

    # v0.30 validates normal and streaming requests here, before queueing them.
    @wraps(original_validate_params)
    def validate_params(self, params, supported_tasks):
        if (
            tree_spec_enabled(self.vllm_config)
            and isinstance(params, SamplingParams)
            and params.temperature > 0
        ):
            raise VLLMValidationError(
                "Tree verification currently supports only temperature 0.",
                parameter="temperature",
                value=params.temperature,
            )
        return original_validate_params(self, params, supported_tasks)

    validate_params._ascend_tree_temperature_guard = True
    InputProcessor._validate_params = validate_params
