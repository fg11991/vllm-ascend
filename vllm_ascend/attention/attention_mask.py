#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os

import torch

from vllm_ascend import envs as envs_ascend

from vllm_ascend.attention.tree_spec import (
    dummy_tree_mask_for_capture,
    dummy_tree_visibility,
    need_dummy_tree_visibility_for_capture,
    seq_lens_are_tree_query,
    tree_query_len,
    tree_verify_shape,
)
from vllm_ascend.platform import ModelConfig
from vllm_ascend.utils import singleton


def _generate_attn_mask(max_seq_len, dtype):
    # Construct lower triangle matrix.
    mask_flag = torch.ones((max_seq_len, max_seq_len), dtype=torch.bool).tril_()
    # Create upper triangle matrix used to mark mask positions.
    mask_flag = ~mask_flag
    # Currently for fp16 dtype, the mask value should be set to -inf.
    # TODO: Eliminate this part in the future.
    mask_value = float("-inf") if dtype == torch.float16 else 1
    attn_mask = torch.zeros(size=(max_seq_len, max_seq_len), dtype=dtype).masked_fill_(mask_flag, mask_value)
    return attn_mask

def align_up(value, alignment=128):
    return ((value + alignment - 1) // alignment) * alignment


def _tree_query_len() -> int | None:
    return tree_query_len()


def _tree_spec_mask_caps() -> tuple[int, int, int] | None:
    """Max (num_decode, query_len, kv_len) when tree spec is enabled."""
    query_len = tree_query_len()
    if query_len is None:
        return None
    max_num_seqs = 1
    max_model_len = query_len
    try:
        from vllm.config import get_current_vllm_config

        vcfg = get_current_vllm_config()
        max_num_seqs = int(vcfg.scheduler_config.max_num_seqs)
        max_model_len = int(vcfg.model_config.max_model_len)
    except (RuntimeError, AssertionError):
        pass
    return (
        max_num_seqs,
        query_len,
        align_up(max_model_len, 128),
    )


def _dummy_tree_visibility(
    num_decode: int,
    device: torch.device,
    budget: int | None = None,
) -> torch.Tensor:
    return dummy_tree_visibility(num_decode, device, budget=budget)


def tree_fia_bsnd_shape(num_tokens: int) -> tuple[int, int] | None:
    return tree_verify_shape(num_tokens)


def _seq_lens_are_tree_query(
    seq_lens: torch.Tensor | None, num_decode: int
) -> bool:
    return seq_lens_are_tree_query(seq_lens, num_decode)


def _need_dummy_tree_mask_for_capture() -> bool:
    return need_dummy_tree_visibility_for_capture()

@singleton
class AttentionMaskBuilder:
    def __init__(self, device: torch.device):
        self.attn_mask_cache = None
        self._seq_len_cached = 0
        self.device = device
        self.chunked_prefill_attn_mask = None
        # Growable tree-decode FIA mask; reused via fill_ + slice.
        self._tree_attn_mask: torch.Tensor | None = None
        self._tree_mask_caps = (0, 0, 0)  # (num_decode, query_len, kv_len)
        self._tree_spec_caps: tuple[int, int, int] | None = None
        # Contiguous [B, Q, KV] for FIA BSND + sparse_mode=0. Capture weak-refs
        # this buffer; do not return a temporary cat/contiguous tensor.
        self._tree_fia_bsnd: torch.Tensor | None = None
        self._tree_mask_done: tuple | None = None
        self._tree_mask_use_host_seq_lens = envs_ascend.VLLM_ASCEND_TREE_MASK_HOST_SEQ_LENS
        self._tree_mask_validate_host_seq_lens = envs_ascend.VLLM_ASCEND_TREE_MASK_VALIDATE_HOST_SEQ_LENS
        self._tree_mask_decode_steps = 0
        self._tree_mask_checked_steps = 0
        self._tree_mask_checked_full_steps = 0
        self._tree_mask_checked_rows = 0
        self._tree_mask_fallback_steps = 0

    def configure_tree_mask(
        self, max_num_decode: int, query_len: int, kv_len: int
    ) -> None:
        """Pin max mask shape from VllmConfig (capture does not always have it)."""
        self._tree_spec_caps = (max_num_decode, query_len, kv_len)
        self._tree_fia_bsnd = torch.empty(
            max_num_decode, query_len, kv_len, dtype=torch.bool, device=self.device
        )

    def _sync_tree_fia_bsnd(self, num_decode: int, query_len: int, kv_len: int) -> None:
        """Copy 4D [B, 1, Q, KV] into the 3D FIA buffer before graph replay.

        v2 run_fullgraph replays first and updates FIA params after, so the
        captured 3D pointer must already hold this step's tree mask.
        """
        if self._tree_attn_mask is None:
            return
        src = self._tree_attn_mask[:num_decode, 0, :query_len, :kv_len]
        if (
            self._tree_fia_bsnd is None
            or self._tree_fia_bsnd.shape[0] < num_decode
            or self._tree_fia_bsnd.shape[1] < query_len
            or self._tree_fia_bsnd.shape[2] < kv_len
            or self._tree_fia_bsnd.device != src.device
            or self._tree_fia_bsnd.dtype != src.dtype
        ):
            cap = self._tree_spec_caps
            self._tree_fia_bsnd = torch.empty(
                max(num_decode, cap[0] if cap else num_decode),
                max(query_len, cap[1] if cap else query_len),
                max(kv_len, cap[2] if cap else kv_len),
                dtype=src.dtype,
                device=src.device,
            )
        self._tree_fia_bsnd[:num_decode, :query_len, :kv_len].copy_(src)
        if self._tree_fia_bsnd.shape[0] > num_decode:
            self._tree_fia_bsnd[num_decode:, :query_len, :kv_len].fill_(True)

    def as_bsnd_fia_mask(
        self,
        attn_mask: torch.Tensor | None,
        batch_size: int,
        q_len: int,
    ) -> torch.Tensor | None:
        """Return the 3D [B, Q, KV] slice FIA captured (stable pointer).

        Content is written in ``_sync_tree_fia_bsnd`` during prepare_attn.
        Do not allocate a new tensor here — that would dangle the graph weak-ref.
        """
        buf = self._tree_fia_bsnd
        if buf is not None and buf.shape[0] >= batch_size and buf.shape[1] >= q_len:
            return buf[:batch_size, :q_len]
        if attn_mask is None or attn_mask.ndim < 3:
            return None
        src = attn_mask[:, 0] if attn_mask.ndim == 4 else attn_mask
        src_b, src_q, src_kv = src.shape
        if src_q < q_len:
            return None
        self._tree_fia_bsnd = torch.empty(
            max(batch_size, src_b), src_q, src_kv, dtype=src.dtype, device=src.device
        )
        n = min(src_b, batch_size)
        self._tree_fia_bsnd[:n, :src_q, :src_kv].copy_(src[:n])
        if n < batch_size:
            self._tree_fia_bsnd[n:batch_size, :src_q, :src_kv].fill_(True)
        return self._tree_fia_bsnd[:batch_size, :src_q, :src_kv]

    def _resolved_tree_caps(self) -> tuple[int, int, int] | None:
        return self._tree_spec_caps or _tree_spec_mask_caps()

    def get_attn_mask(self, max_seq_len: int, dtype: torch.dtype):
        if self.attn_mask_cache is None or max_seq_len > self._seq_len_cached:
            self.attn_mask_cache = _generate_attn_mask(max_seq_len, dtype)
            self._seq_len_cached = max_seq_len
        assert self.attn_mask_cache is not None, "Something is wrong in generate_attn_mask."
        if self.attn_mask_cache.dtype != dtype:
            self.attn_mask_cache = self.attn_mask_cache.to(dtype)
        return self.attn_mask_cache[:max_seq_len, :max_seq_len].contiguous().to(self.device, non_blocking=True)

    def get_splitfuse_attn_mask(self) -> torch.Tensor:
        if self.chunked_prefill_attn_mask is None:
            self.chunked_prefill_attn_mask = (
                torch.triu(torch.ones(2048, 2048), diagonal=1).to(torch.int8).to(self.device)
            )
        return self.chunked_prefill_attn_mask

    def get_attention_mask(self, causal: bool,
                           model_config: ModelConfig,
                           tree_visibility: torch.Tensor | None = None,
                           seq_lens: torch.Tensor | None = None,
                           num_decode: int = 0,
                           num_tokens: int = 0,
                           for_capture: bool = False,
                           common_attn_metadata=None,
                           ):
        if not causal:
            # FIA applies any provided mask as defaultMask (sparse_mode=0),
            # which would wrongly mask out the upper triangle for
            # bidirectional attention, so non-causal attention must not
            # carry a mask here. The 310P mask builder overrides this
            # because its attention operators require an explicit
            # non-masking mask instead.
            return None

        if num_decode > 0:
            tree_shaped = (
                num_tokens > 0 and dummy_tree_mask_for_capture(num_tokens, num_decode)
            )
            if (
                tree_visibility is None
                and (
                    tree_shaped
                    if for_capture
                    else (
                        need_dummy_tree_visibility_for_capture()
                        and seq_lens_are_tree_query(seq_lens, num_decode)
                    )
                )
            ):
                tree_visibility = dummy_tree_visibility(num_decode, self.device)
            if tree_visibility is not None:
                # Dummy FULL gears that are not k × (1+budget) must keep the
                # 2D splitfuse mask. TND + sparse 3 rejects a 4D tree mask.
                if for_capture and not tree_shaped:
                    return self.get_splitfuse_attn_mask()
                if not for_capture and common_attn_metadata is not None:
                    from vllm_ascend.ascend_config import get_ascend_config

                    # Qwen short chain steps can use its causal mask. A ragged
                    # branching step cannot use TND without exposing siblings.
                    query_lens = common_attn_metadata.query_start_loc_cpu[:num_decode + 1].diff()
                    tree_width = 1 + tree_visibility.shape[-1]
                    if query_lens.numel() != num_decode or not bool((query_lens == tree_width).all()):
                        if get_ascend_config().tree_spec_config.topk <= 1 or bool((query_lens <= 1).all()):
                            return self.get_splitfuse_attn_mask()
                        raise NotImplementedError("Qwen branching tree attention requires uniform verification rows")
                return self.get_tree_attention_mask(
                    tree_visibility, seq_lens, num_decode, for_capture=for_capture,
                    common_attn_metadata=common_attn_metadata,
                )

        if model_config.runner_type == "pooling":
            return self.get_attn_mask(2048, torch.bool)

        return self.get_splitfuse_attn_mask()

    def _validate_tree_mask_host_seq_lens(
        self, common_metadata, seq_lens, mirror, num_mask, num_decode, query_len,
    ) -> None:
        prefill = getattr(common_metadata, "is_prefilling", None)
        real_decode = (
            seq_lens.device.type != "cpu"
            and num_mask == num_decode > 0
            and getattr(common_metadata, "num_actual_tokens", None) == num_decode * query_len
            and prefill is not None
            and prefill.device.type == "cpu"
            and prefill.shape[0] >= num_decode
            and not bool(prefill[:num_decode].any())
        )
        if real_decode:
            self._tree_mask_decode_steps += 1
        if mirror is not None:
            expected = seq_lens[:num_mask].detach().cpu()
            if not torch.equal(mirror, expected):
                different = (mirror != expected).nonzero(as_tuple=True)[0].tolist()
                message = (
                    f"V5_E5_MASK_MIRROR event=mismatch pid={os.getpid()} device={seq_lens.device} "
                    f"decode_step={self._tree_mask_decode_steps} real_decode={real_decode} "
                    f"different_rows={different} host={mirror.tolist()} device_values={expected.tolist()}"
                )
                print(message, flush=True)
                raise RuntimeError(message)
        if not real_decode:
            return
        if mirror is None:
            self._tree_mask_fallback_steps += 1
        else:
            self._tree_mask_checked_steps += 1
            self._tree_mask_checked_rows += num_mask
            at_max_residency = self._tree_spec_caps is not None and num_decode == self._tree_spec_caps[0]
            if at_max_residency:
                self._tree_mask_checked_full_steps += 1
        if (
            self._tree_mask_decode_steps == 1
            or self._tree_mask_decode_steps % 100 == 0
            or (mirror is None and self._tree_mask_fallback_steps == 1)
            or (mirror is not None and at_max_residency and self._tree_mask_checked_full_steps == 2000)
        ):
            event = "fallback" if mirror is None else "match"
            print(
                f"V5_E5_MASK_MIRROR event={event} pid={os.getpid()} device={seq_lens.device} "
                f"decode_step={self._tree_mask_decode_steps} checked_steps={self._tree_mask_checked_steps} "
                f"checked_full_residency_steps={self._tree_mask_checked_full_steps} "
                f"checked_rows={self._tree_mask_checked_rows} fallback_steps={self._tree_mask_fallback_steps} "
                f"rows={num_mask} query_width={query_len}",
                flush=True,
            )

    def get_tree_attention_mask(self, tree_visibility: torch.Tensor,
                                seq_lens: torch.Tensor,
                                num_decode,
                                for_capture: bool = False,
                                common_attn_metadata=None):
        max_nodes = tree_visibility.shape[-1]
        query_len = 1 + max_nodes
        max_caps = self._resolved_tree_caps()
        if max_caps is not None:
            query_len = max(query_len, max_caps[1])
        num_mask = min(num_decode, tree_visibility.shape[0], seq_lens.shape[0])
        # The target builder may pass device sequence lengths. Only the exact
        # runner-owned public host mirror is interchangeable for mask writes.
        mask_seq_lens = seq_lens
        mirror = None
        if (
            (self._tree_mask_use_host_seq_lens or self._tree_mask_validate_host_seq_lens)
            and not for_capture
            and getattr(common_attn_metadata, "seq_lens_host_exact", False)
        ):
            host = common_attn_metadata.seq_lens_cpu
            if host is not None and host.device.type == "cpu" and host.ndim == 1 and host.shape[0] >= num_mask:
                mirror = host[:num_mask]
                if self._tree_mask_use_host_seq_lens:
                    mask_seq_lens = mirror
        if max_caps is not None:
            kv_len = max_caps[2]
            alloc_b = max(num_decode, max_caps[0])
            alloc_q = max(query_len, max_caps[1])
            alloc_kv = kv_len
        else:
            kv_len = align_up(int(mask_seq_lens[:num_mask].max()), 128)
            alloc_b, alloc_q, alloc_kv = num_decode, query_len, kv_len
        # Paged FIA custom mask is (B, 1, Q_S, KV_S). A 3D (B, Q, Kv) tensor
        # looks like (Q, Kv) at bs=1 but shares the leading request's mask at bs>1.
        # Allocate once to max caps so FULL capture/replay keep a stable pointer.
        cap_b, cap_q, cap_kv = self._tree_mask_caps
        if (
            self._tree_attn_mask is None
            or alloc_b > cap_b
            or alloc_q > cap_q
            or alloc_kv > cap_kv
            or self._tree_attn_mask.device != self.device
        ):
            self._tree_attn_mask = torch.empty(
                alloc_b, 1, alloc_q, alloc_kv, dtype=torch.bool, device=self.device
            )
            self._tree_mask_caps = (alloc_b, alloc_q, alloc_kv)
            cap_kv = alloc_kv
        # Use the allocated KV width so graph capture binds a fixed shape.
        attn_mask = self._tree_attn_mask[:num_decode, :, :query_len, :cap_kv]
        qsl = (
            common_attn_metadata.query_start_loc
            if common_attn_metadata is not None
            else None
        )
        done = self._tree_mask_done
        if (
            done is not None
            and qsl is not None
            and done[0] is tree_visibility
            and done[1] is qsl
            and done[2] == num_decode
            and done[3] == query_len
            and done[4] == for_capture
            and done[5] == seq_lens.data_ptr()
        ):
            return attn_mask
        if self._tree_mask_validate_host_seq_lens and not for_capture:
            self._validate_tree_mask_host_seq_lens(
                common_attn_metadata, seq_lens, mirror, num_mask, num_decode, query_len
            )
        # The upstream 64x128 Triton tile exceeds the post1 910B3 compiler's UB.
        # Use the upstream tensor fallback until a compatible tile is validated.
        attn_mask.fill_(True)
        for i in range(num_mask):
            req_mask = attn_mask[i, 0]
            prev_kv_len = int(mask_seq_lens[i]) - query_len
            # A padded request has no logical prefix or tree nodes to expose.
            if prev_kv_len < 0:
                continue
            req_mask[:, : prev_kv_len + 1] = False
            # tree_visibility: True = can attend; FIA bool mask: True = masked out.
            # Draft columns are slot-indexed (contiguous j). KV slot_mapping uses
            # unique token-index coordinates while RoPE positions stay depth-based.
            draft_start = prev_kv_len + 1
            req_mask[1:1 + max_nodes, draft_start : draft_start + max_nodes] = ~tree_visibility[i]
        self._sync_tree_fia_bsnd(num_decode, query_len, cap_kv)
        if qsl is not None:
            self._tree_mask_done = (
                tree_visibility, qsl, num_decode, query_len, for_capture,
                seq_lens.data_ptr(),
            )
        return attn_mask
