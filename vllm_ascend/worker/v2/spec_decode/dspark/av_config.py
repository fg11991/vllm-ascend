# SPDX-License-Identifier: Apache-2.0
"""Gate the optional Ascend DSpark adaptive-verification integration."""

from vllm.config import VllmConfig

from vllm_ascend import envs

_MAX_DCUT_DRAFT_TOKENS = 15


def adaptive_verification_enabled(config: VllmConfig) -> bool:
    spec = getattr(config, "speculative_config", None)
    if (
        not envs.VLLM_ASCEND_DSPARK_AV_ADAPT
        or spec is None
        or spec.method != "dspark"
        or not spec.enable_adaptive_verification
        or not 1 <= spec.num_speculative_tokens <= _MAX_DCUT_DRAFT_TOKENS
    ):
        return False
    parallel = config.parallel_config
    return (
        parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not getattr(parallel, "enable_dbo", False)
        and config.lora_config is None
    )
