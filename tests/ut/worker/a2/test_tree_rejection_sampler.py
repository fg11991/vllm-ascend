# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression coverage for tree sampling with the vLLM 0.30 grammar protocol."""

from types import SimpleNamespace

import torch

from vllm_ascend.worker.v2.spec_decode.tree import rejection_sampler


def test_structured_tree_row_can_only_emit_grammar_masked_root(monkeypatch):
    monkeypatch.setattr(
        rejection_sampler,
        "get_ascend_config",
        lambda: SimpleNamespace(tree_spec_config=SimpleNamespace(topk=1)),
    )
    sampler = rejection_sampler.TreeRejectionSampler(
        SimpleNamespace(
            compute_nans=False,
            req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.zeros(2, dtype=torch.int32))),
        ),
        SimpleNamespace(
            num_speculative_tokens=2,
            enable_adaptive_verification=False,
            rejection_sample_method="standard",
        ),
        torch.device("cpu"),
        preserve_tree_path=True,
    )
    input_batch = SimpleNamespace(
        num_reqs=2,
        cu_num_logits=torch.tensor([0, 3, 6], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
        seq_lens=torch.tensor([3, 3], dtype=torch.int32),
        idx_mapping=torch.tensor([0, 1]),
        tree_tokens=torch.tensor([[5, 6], [5, 6]]),
        tree_depths=torch.tensor([[1, 2], [1, 2]], dtype=torch.int32),
        tree_parents=torch.tensor([[0, 1], [0, 1]], dtype=torch.int32),
        tree_num_nodes=torch.tensor([2, 2], dtype=torch.int32),
        tree_visibility=torch.ones((2, 2, 2), dtype=torch.bool).tril(),
        tree_first_child=torch.tensor([[1, 2, -1], [1, 2, -1]], dtype=torch.int32),
        tree_next_sibling=torch.full((2, 3), -1, dtype=torch.int32),
        tree_grammar_rows=torch.tensor([True, False]),
    )

    # The already-masked root token still matches a child. The structured row
    # must keep the root as its endpoint because no child logits were masked.
    logits = torch.full((6, 10), -float("inf"))
    logits[torch.arange(6), torch.tensor([5, 6, 8, 5, 6, 8])] = 0
    result = sampler(logits, input_batch)

    assert result.sampled_token_ids.tolist() == [[5, -1, -1], [5, 6, 8]]
    assert result.num_sampled.tolist() == [1, 3]
    assert result.num_rejected.tolist() == [2, 0]
    assert input_batch.path_node_ids.tolist() == [[-1, -1], [1, 2]]
    assert input_batch.tree_acceptance.endpoint_node.tolist() == [0, 2]
