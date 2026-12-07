# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator
from vllm.exceptions import VLLMValidationError

EXPECTED_VERIFY_TOKENS = "expected_verify_tokens"
REASONING_VERIFY_TOKENS = "reasoning_verify_tokens"
SCENARIO_VERIFICATION_CONFIG = "scenario_verification_config"


class ScenarioVerificationConfig(BaseModel):
    """Per-request target verification limits, including the anchor token."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: StrictBool = False
    enable_reasoning_phase: StrictBool = False
    default_verify_tokens: Annotated[int, Field(strict=True, ge=1)] | None = None
    strict_request_validation: StrictBool = False
    log_interval: Annotated[int, Field(strict=True, ge=0)] = 50

    @model_validator(mode="after")
    def _validate_reasoning_phase(self) -> "ScenarioVerificationConfig":
        if self.enable_reasoning_phase and not self.enabled:
            raise ValueError("scenario_verification_config.enable_reasoning_phase requires enabled=true")
        return self

    def validate_width(self, max_verify_tokens: int) -> None:
        if self.default_verify_tokens is not None and self.default_verify_tokens > max_verify_tokens:
            raise ValueError(f"scenario_verification_config.default_verify_tokens must be <= {max_verify_tokens}")

    def resolve(self, extra_args: Mapping | None, max_verify_tokens: int) -> int | None:
        if not self.enabled:
            return None
        if extra_args is None or EXPECTED_VERIFY_TOKENS not in extra_args:
            return self.default_verify_tokens if self.default_verify_tokens is not None else max_verify_tokens
        return self._resolve_width(extra_args[EXPECTED_VERIFY_TOKENS], EXPECTED_VERIFY_TOKENS, max_verify_tokens)

    def resolve_reasoning(self, extra_args: Mapping | None, max_verify_tokens: int) -> int | None:
        if extra_args is None or REASONING_VERIFY_TOKENS not in extra_args:
            return None
        if not self.enable_reasoning_phase:
            raise verification_error(
                "reasoning_verify_tokens requires scenario_verification_config.enable_reasoning_phase=true",
                REASONING_VERIFY_TOKENS,
            )
        return self._resolve_width(extra_args[REASONING_VERIFY_TOKENS], REASONING_VERIFY_TOKENS, max_verify_tokens)

    def _resolve_width(self, value: object, parameter: str, max_verify_tokens: int) -> int:
        if type(value) is not int or value < 1:
            raise verification_error(f"{parameter} must be a positive integer", parameter)
        if value > max_verify_tokens and self.strict_request_validation:
            raise verification_error(f"{parameter} must be <= {max_verify_tokens}", parameter)
        return min(value, max_verify_tokens)


_DISABLED_CONFIG = ScenarioVerificationConfig()


def read_scenario_verification_config(vllm_config) -> ScenarioVerificationConfig:
    raw = (getattr(vllm_config, "additional_config", None) or {}).get(SCENARIO_VERIFICATION_CONFIG, _DISABLED_CONFIG)
    return ScenarioVerificationConfig.model_validate(raw)


def scenario_verification_enabled(config) -> bool:
    return read_scenario_verification_config(config).enabled


def verification_error(message: str, parameter: str = EXPECTED_VERIFY_TOKENS) -> VLLMValidationError:
    return VLLMValidationError(message, parameter=parameter)
