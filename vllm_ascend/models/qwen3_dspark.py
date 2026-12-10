from collections.abc import Iterable, Iterator

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM

from vllm_ascend.models.quarot_utils import align_draft_weights


class AscendQwen3DSparkForCausalLM(Qwen3DSparkForCausalLM):
    has_draft_id_mapping: bool = False
    has_own_lm_head_weights: bool = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        config = self.config
        self.enable_confidence_head = bool(getattr(config, "enable_confidence_head", False))

    def compute_confidence(self, head_hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        """Per-position acceptance probability for each drafted token."""
        if not self.enable_confidence_head:
            raise RuntimeError("The DSpark confidence head is disabled.")
        assert self.model.confidence_head is not None
        confidence = torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))
        # Non-finite estimates must not poison the adaptive budget or its
        # device-side draft ranking. Target verification checks every draft.
        return torch.nan_to_num(confidence, nan=1.0)

    def configure_target_aux_hidden_capture(self, target_model: torch.nn.Module) -> None:
        """Select draft auxiliary inputs, without changing target Eager/Graph mode."""
        set_capture_mode = getattr(target_model, "set_dspark_aux_capture_materialized", None)
        if set_capture_mode is None:
            get_language_model = getattr(target_model, "get_language_model", None)
            if callable(get_language_model):
                set_capture_mode = getattr(get_language_model(), "set_dspark_aux_capture_materialized", None)
        if set_capture_mode is not None:
            set_capture_mode(True)

    def _note_checkpoint_contents(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        has_embeddings = False
        for name, weight in weights:
            if "t2d" not in name:
                self.has_draft_id_mapping |= "d2t" in name
                self.has_own_lm_head_weights |= "lm_head" in name
                has_embeddings |= "embed_tokens" in name
            yield name, weight
        if self.config.vocab_size > self.target_vocab_size and not has_embeddings:
            raise ValueError("Qwen3 DSpark checkpoints with expanded input vocabularies must include embed_tokens.")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        self.has_draft_id_mapping = False
        self.has_own_lm_head_weights = False
        result = super().load_weights(self._note_checkpoint_contents(weights))
        if self.draft_id_to_target_id is not None:
            # The upstream loader now keeps reduced heads through sharing.
            # QuaRot must also preserve this head until its mapped rows are filled.
            self.has_own_lm_head = True
        return result

    def post_process(self, vllm_config: VllmConfig) -> None:
        align_draft_weights(self, self.model.fc, vllm_config)
