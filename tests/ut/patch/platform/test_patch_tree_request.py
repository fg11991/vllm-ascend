# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

from vllm_ascend.patch.platform import patch_tree_request


def test_tree_temperature_guard_covers_prebuilt_requests_and_preserves_chain(monkeypatch):
    class InputProcessor:
        def __init__(self, enabled):
            self.vllm_config = SimpleNamespace(additional_config={"tree_spec_config": {"enabled": enabled}})

        def _validate_params(self, params, supported_tasks):
            return params.temperature

        @staticmethod
        def assign_request_id(request):
            return "assigned"

    monkeypatch.setattr(patch_tree_request, "InputProcessor", InputProcessor)
    patch_tree_request.install_tree_temperature_guard()
    installed_init = InputProcessor.__init__
    patch_tree_request.install_tree_temperature_guard()
    assert InputProcessor.__init__ is installed_init

    stochastic = SamplingParams(temperature=0.7)
    direct_request = SimpleNamespace(sampling_params=stochastic)
    chain = InputProcessor(enabled=False)
    tree = InputProcessor(enabled=True)

    assert chain._validate_params.__func__ is InputProcessor._validate_params
    assert chain._validate_params(stochastic, ("generate",)) == 0.7
    assert chain.assign_request_id(direct_request) == "assigned"
    assert tree._validate_params(SamplingParams(temperature=0), ("generate",)) == 0
    with pytest.raises(VLLMValidationError, match="only temperature 0"):
        tree._validate_params(stochastic, ("generate",))
    with pytest.raises(VLLMValidationError, match="only temperature 0"):
        tree.assign_request_id(direct_request)
