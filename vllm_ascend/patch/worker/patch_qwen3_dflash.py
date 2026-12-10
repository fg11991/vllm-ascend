import torch
import torch.nn.functional as F
import torch_npu
import vllm.model_executor.models.qwen3_dflash as dflash_model
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM, DFlashQwen3Model
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkModel
from vllm.model_executor.models.utils import WeightsMapper
from vllm.model_executor.utils import refill_derived

from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.utils import maybe_trans_nz

try:
    import vllm.model_executor.models.lilicorr as lilicorr_module
except ModuleNotFoundError as exc:
    if exc.name != "vllm.model_executor.models.lilicorr":
        raise
    # LiLiCorr is supplied by an upstream vLLM change. Keep this general
    # DFlash patch importable while the paired vLLM revision lacks the model.
    lilicorr_module = None

if lilicorr_module is not None:
    # LiLiCorr.__init__ assigns this imported symbol to self.decoder_layer_cls
    # when convolution is enabled, overriding any subclass-level factory.
    # Patch the worker-local binding before construction to retain the upstream
    # head/loader without duplicating its constructor. This has no hot-path cost.
    # Remove when upstream exposes a platform-selectable convolution factory.
    lilicorr_module.DFlash2Qwen3DecoderLayer = DFlash2Qwen3DecoderLayer


_original_get_draft_quant_config = dflash_model.get_draft_quant_config
_original_build_context_kv_buffers = Qwen3DSparkModel._build_context_kv_buffers


def _get_draft_quant_config(vllm_config: VllmConfig):
    spec = vllm_config.speculative_config
    draft = spec.draft_model_config if spec is not None else None
    quant_config = vllm_config.quant_config
    if (
        spec is None
        or spec.method != "dspark"
        or draft is None
        or draft.hf_config.model_type != "qwen3"
        or draft.model == vllm_config.model_config.model
        or draft.quantization != AscendModelSlimConfig.get_name()
        or not isinstance(quant_config, AscendModelSlimConfig)
    ):
        return _original_get_draft_quant_config(vllm_config)

    # Keep the draft loader's packed QKV and gate/up mappings and translate
    # standalone checkpoint prefixes to the runtime's offset draft layers.
    start_layer = vllm_config.model_config.get_total_num_hidden_layers()
    prefixes = {f"layers.{i}.": f"model.layers.{start_layer + i}." for i in range(draft.hf_config.num_hidden_layers)}
    prefixes.update({"fc.": "model.fc.", "markov_head.": "model.markov_head."})
    quant_config.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix=prefixes))
    return quant_config


def _build_dspark_context_kv_buffers(
    self: Qwen3DSparkModel, layers_attn: list[torch.nn.Module], has_bias: bool
) -> None:
    _original_build_context_kv_buffers(self, layers_attn, has_bias)
    if not layers_attn or not all(
        isinstance(getattr(attn.qkv_proj.quant_method, "quant_method", None), AscendW8A8DynamicLinearMethod)
        for attn in layers_attn
    ):
        # The existing per-layer projection handles mixed or other quantization.
        refill_derived(self, "_fused_w8a8_kv_weight", None)
        refill_derived(self, "_fused_w8a8_kv_scale", None)
        refill_derived(self, "_fused_w8a8_kv_bias", None)
        return

    # vLLM calls the model's finalize hook after quant methods run. W8A8
    # QKV weights are then logical [input, output] with optional NZ storage.
    kv_weights = []
    for attn in layers_attn:
        weight = attn.qkv_proj.weight
        if weight.device.type == "npu":
            weight = torch_npu.npu_format_cast(weight, torch_npu.Format.ND)
        kv_weights.append(weight[:, attn.q_size :])
    weight = torch.cat(kv_weights, dim=1)
    scale = torch.cat([attn.qkv_proj.weight_scale[attn.q_size :].flatten() for attn in layers_attn])
    bias = torch.cat([attn.qkv_proj.bias[attn.q_size :] for attn in layers_attn]) if has_bias else None
    refill_derived(self, "_fused_w8a8_kv_weight", maybe_trans_nz(weight))
    refill_derived(self, "_fused_w8a8_kv_scale", scale)
    refill_derived(self, "_fused_w8a8_kv_bias", bias)


def _project_context_kv(
    self,
    context_states: torch.Tensor,
    num_ctx: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    normed_context_states = self.hidden_norm(context_states)
    if (weight := getattr(self, "_fused_w8a8_kv_weight", None)) is not None:
        quantized, per_token_scale = torch_npu.npu_dynamic_quant(normed_context_states)
        all_kv_flat = torch_npu.npu_quant_matmul(
            quantized,
            weight,
            self._fused_w8a8_kv_scale,
            pertoken_scale=per_token_scale,
            bias=self._fused_w8a8_kv_bias,
            output_dtype=normed_context_states.dtype,
        )
        all_kv = all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
    elif self._fused_kv_weight is not None:
        all_kv_flat = F.linear(normed_context_states, self._fused_kv_weight, self._fused_kv_bias)
        all_kv = all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
    else:
        # Packed quantized weights must run through their linear method.
        layer_kv = []
        for proj, q_size in zip(self._context_qkv_projs, self._context_q_sizes, strict=True):
            qkv, _ = proj(normed_context_states)
            layer_kv.append(qkv[:, q_size:].view(num_ctx, 2, num_kv_heads, head_dim))
        all_kv = torch.stack(layer_kv, dim=1)

    all_kv = all_kv.permute(2, 1, 0, 3, 4).contiguous()
    return all_kv[0], all_kv[1]


def precompute_and_store_context_kv(
    self,
    context_states: torch.Tensor,
    context_positions: torch.Tensor,
    context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
) -> None:
    if not hasattr(self, "_num_attn_layers"):
        self._build_fused_kv_buffers()

    num_ctx = context_states.shape[0]
    L = self._num_attn_layers
    kv = self._kv_size
    hd = self._head_dim
    nkv = self._num_kv_heads

    all_k, all_v = self._project_context_kv(context_states, num_ctx, L, nkv, hd)

    # --- Per-layer RMSNorm K (3D: [num_ctx, nkv, hd] per layer) ---
    all_k_normed = torch.empty_like(all_k)
    for i in range(L):
        k_norm_layer = self.layers[i].self_attn.k_norm
        all_k_normed[i] = k_norm_layer(all_k[i])

    # --- Fused RoPE across all layers ---
    # View as [L * num_ctx, kv] so RoPE sees one big batch (no copy).
    # Ascend RoPE can return a new tensor (e.g. the non-Triton path).
    # Consume its result rather than relying on an in-place update.
    all_k_flat = all_k_normed.view(L * num_ctx, kv)
    positions_repeated = context_positions.repeat(L)
    all_k_flat, _ = self.layers[0].self_attn.rotary_emb(positions_repeated, all_k_flat, None)

    if context_slot_mapping is None:
        return

    v_scale = getattr(self.layers[0].self_attn, "v_scale", None)
    if v_scale is not None:
        all_v.mul_(v_scale)

    # --- Per-layer cache insert ---
    all_k_final = all_k_flat.view(L, num_ctx, nkv, hd)
    per_layer = isinstance(context_slot_mapping, (list, tuple))
    for i in range(L):
        slot_mapping = context_slot_mapping[i] if per_layer else context_slot_mapping
        if slot_mapping is None:
            continue
        attn = self._attn_layers[i]
        kv_cache = attn.kv_cache
        attn.impl.do_kv_cache_update(
            attn,
            all_k_final[i],
            all_v[i],
            kv_cache,
            slot_mapping,
        )


dflash_model.get_draft_quant_config = _get_draft_quant_config
Qwen3DSparkModel._build_context_kv_buffers = _build_dspark_context_kv_buffers
DFlashQwen3Model._project_context_kv = _project_context_kv
DFlashQwen3Model.precompute_and_store_context_kv = precompute_and_store_context_kv

_orig_read_mask_embedding = DFlashQwen3ForCausalLM._read_mask_embedding


def _read_mask_embedding(self) -> torch.Tensor | None:
    try:
        return _orig_read_mask_embedding(self)
    except Exception as exc:
        # The optional override is absent in many DFlash checkpoints. The
        # ModelScope Hugging Face adapter raises NotExistError for this case,
        # while the upstream helper expects a missing file to return None.
        # Keep malformed files, missing repositories, and other errors visible.
        missing_override = (
            type(exc).__module__ == "modelscope.hub.errors"
            and type(exc).__name__ == "NotExistError"
            and str(exc).startswith("The file path: mask_embedding.pt not exist in:")
        )
        if not missing_override:
            raise
        return None


DFlashQwen3ForCausalLM._read_mask_embedding = _read_mask_embedding
