from dataclasses import replace
from functools import wraps

from vllm.v1.engine.core import EngineCore
from vllm.v1.spec_decode.metrics import SpecDecodingStats


def _observe_draft(self, num_draft_tokens: int, num_accepted_tokens: int):
    """Count drafts even when num_draft_tokens exceeds num_spec_tokens.

    Tree spec can schedule ``budget`` nodes while per-position vectors stay
    length ``num_speculative_tokens`` (chain depth) for logging/Prometheus.
    Scalar totals still include every draft node.
    """
    self.num_drafts += 1
    self.num_draft_tokens += num_draft_tokens
    self.num_accepted_tokens += num_accepted_tokens
    n_acc = min(num_accepted_tokens, len(self.num_accepted_tokens_per_pos))
    n_draft = min(num_draft_tokens, len(self.num_draft_tokens_per_pos))
    for i in range(n_acc):
        self.num_accepted_tokens_per_pos[i] += 1
    for i in range(n_draft):
        self.num_draft_tokens_per_pos[i] += 1


class _TreeSpecDecodingStats(SpecDecodingStats):
    # Keep the standard class untouched for schedulers without tree speculation.
    observe_draft = _observe_draft


def _tree_verify_width(scheduler, tree_config) -> int:
    vllm_config = scheduler.vllm_config
    tree_enabled = scheduler.num_spec_tokens > 0 and int(tree_config["topk"]) > 1
    # Async scheduling has to reserve tree verification rows for every
    # tree-backed draft. Keep historical eager DSV4 behavior unchanged.
    async_tree = tree_enabled and bool(vllm_config.scheduler_config.async_scheduling)
    if async_tree:
        return max(scheduler.num_spec_tokens, int(tree_config["budget"]))
    if tree_enabled and vllm_config.model_config.enforce_eager:
        from vllm_ascend.worker.v2.spec_decode import dsv4_dspark_draft

        if dsv4_dspark_draft(vllm_config):
            return max(scheduler.num_spec_tokens, int(tree_config["budget"]))
    return scheduler.num_spec_tokens


def _tree_async_placeholder_width(scheduler, tree_config, verify_width: int) -> int:
    """Width of async placeholders for a topk>1 tree.

    The worker still proposes K draft depths while the next target reserves
    the full tree verify width. The worker must later replace this fixed
    placeholder with the actual selected node width for structured output.
    """
    config = scheduler.vllm_config
    if bool(config.scheduler_config.async_scheduling) and int(tree_config["topk"]) > 1:
        return verify_width
    return scheduler.num_spec_tokens


def _patch_tree_verify_width(scheduler, tree_config) -> None:
    # Bind the wrapper after scheduler construction so custom scheduler classes also stay unchanged.
    original_schedule = scheduler.schedule

    @wraps(original_schedule)
    def schedule(*args, **kwargs):
        self = scheduler
        draft_depth = self.num_spec_tokens
        verify_width = _tree_verify_width(self, tree_config)
        if verify_width == draft_depth:
            return original_schedule(*args, **kwargs)
        try:
            self.num_spec_tokens = verify_width
            output = original_schedule(*args, **kwargs)
        finally:
            self.num_spec_tokens = draft_depth
        output.num_spec_tokens_to_schedule = draft_depth
        async_placeholder = getattr(self, "_spec_token_placeholders", None)
        placeholder_width = _tree_async_placeholder_width(self, tree_config, verify_width)
        if async_placeholder is not None and len(async_placeholder) != placeholder_width:
            placeholder = [-1] * placeholder_width
            self._spec_token_placeholders = placeholder
            for req_id in output.num_scheduled_tokens:
                request = self.requests[req_id]
                if request.spec_token_ids is async_placeholder:
                    request.spec_token_ids = placeholder
        return output

    scheduler.schedule = schedule


def _patch_tree_stats(scheduler) -> None:
    original_make_stats = scheduler.make_spec_decoding_stats

    @wraps(original_make_stats)
    def make_spec_decoding_stats(spec_decoding_stats, num_draft_tokens, *args, **kwargs):
        if spec_decoding_stats is None and scheduler.log_stats and num_draft_tokens:
            spec_decoding_stats = _TreeSpecDecodingStats.new(scheduler.num_spec_tokens)
        return original_make_stats(spec_decoding_stats, num_draft_tokens, *args, **kwargs)

    scheduler.make_spec_decoding_stats = make_spec_decoding_stats


def _patch_tree_grammar_mask(scheduler) -> None:
    original_get_mask = scheduler.get_grammar_bitmask

    @wraps(original_get_mask)
    def get_grammar_bitmask(scheduler_output):
        if scheduler_output.has_structured_output_requests:
            # vLLM 0.30.0 allocates grammar masks by chain depth; structured tree rows verify only the root.
            scheduler_output = replace(scheduler_output, scheduled_spec_decode_tokens={})
        return original_get_mask(scheduler_output)

    scheduler.get_grammar_bitmask = get_grammar_bitmask


def patch_tree_spec_decode_stats() -> None:
    # The tree validator installs this hook only for enabled configurations, never at import time.
    if getattr(EngineCore, "_ascend_tree_spec_stats", False):
        return
    original_init = EngineCore.__init__

    @wraps(original_init)
    def init(self, vllm_config, *args, **kwargs):
        original_init(self, vllm_config, *args, **kwargs)
        tree_config = (vllm_config.additional_config or {}).get("tree_spec_config") or {}
        if tree_config.get("enabled", False):
            _patch_tree_verify_width(self.scheduler, tree_config)
            _patch_tree_stats(self.scheduler)
            _patch_tree_grammar_mask(self.scheduler)

    EngineCore.__init__ = init
    EngineCore._ascend_tree_spec_stats = True
