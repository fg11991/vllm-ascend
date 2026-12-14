#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the loaded Ascend 910 FA4 split-KV tiling without a model or vLLM."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

PREFIX_LENGTHS = (1758, 1830, 1391, 842, 420, 375, 1396, 312)
QUERY = 8
BATCH = len(PREFIX_LENGTHS)
# Ascend 910 FAInferStaticTilingData offsets in int32 words.
HEADER, CORE_SIZE, MAX_CORES = 34, 12, 25


def check_tiling(words: list[int], cores: int) -> int:
    if not 0 < cores <= MAX_CORES or len(words) < HEADER + cores * CORE_SIZE:
        print("无法判定，分块元数据布局不匹配")
        return 2
    need, flag = words[31:33]
    if flag != 1:
        print(f"无法判定，未命中 split-KV，flashDecodeFlag={flag}")
        return 2
    # A zero count disables the idle-core mask, so inspect all hardware cores.
    active = need if 0 < need <= cores else cores
    rows = [(words[i], words[i + 4]) for i in range(HEADER, HEADER + CORE_SIZE * active, CORE_SIZE)]
    print(f"needCoreNum={need} flashDecodeFlag={flag} maxBatchIdx={max(map(max, rows))}")
    for core, (start, end) in enumerate(rows):
        if not 0 <= start <= end < BATCH:
            print(f"复现分块异常：核 {core} 的起止行 ({start}, {end}) 超出合法范围或次序错误")
            return 10
    if need != active or rows[-1][1] != BATCH - 1:
        print("复现分块异常：活跃核数无效或未覆盖最后一行")
        return 10
    print("分块正常")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", action="store_true", help="仅限独占空闲卡。实际下发 attention，旧版可能崩溃")
    kernel = parser.parse_args().kernel
    if kernel:
        os.environ["ASCEND_LAUNCH_BLOCKING"] = "1"

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    name = torch.npu.get_device_name(0)
    if "910" not in name:
        raise RuntimeError(f"此用例仅支持 Ascend 910，当前为 {name}")
    import flash_attn_npu_4 as fa

    so = next(Path(fa.__file__).parent.glob("flash_attn_npu_4*.so"))
    print(f"{name}  {so}  md5={hashlib.md5(so.read_bytes()).hexdigest()}", flush=True)
    torch.manual_seed(72)
    lengths = [x + QUERY for x in PREFIX_LENGTHS]
    max_k = 131072
    if kernel:
        page = 128
        pages = (max(lengths) + page - 1) // page
        max_k = pages * page
        q = torch.randn(BATCH * QUERY, 6, 256, dtype=torch.bfloat16, device="npu")
        shape = (BATCH * pages, page, 1, 256)
        k = torch.randn(shape, dtype=torch.bfloat16, device="npu")
        v = torch.randn(shape, dtype=torch.bfloat16, device="npu")
        table = torch.arange(BATCH * pages, dtype=torch.int32, device="npu").view(BATCH, pages)
    args = dict(
        max_seqlen_q=QUERY,
        max_seqlen_k=max_k,
        seqused_k=torch.tensor(lengths, dtype=torch.int32, device="npu"),
        cu_seqlens_q=torch.arange(BATCH + 1, dtype=torch.int32, device="npu") * QUERY,
        causal=True,
        num_splits=0,
    )
    md = fa.get_scheduler_metadata(
        nheads=6, nheads_kv=1, headdim=256, window_size_left=-1, window_size_right=-1, **args
    )
    result = check_tiling(
        md.cpu().view(torch.int32).flatten().tolist(), torch.npu.get_device_properties(0).cube_core_num
    )
    if kernel and result != 2:
        sys.stdout.flush()
        out = fa.flash_attn_varlen_func(
            q,
            k,
            v,
            page_table=table,
            softmax_scale=256**-0.5,
            window_size=(-1, -1),
            scheduler_metadata=md,
            return_lse=False,
            **args,
        )
        torch.npu.synchronize()
        print(f"kernel 正常返回，output sum={out.float().sum().item():.3f}")
    return result


if __name__ == "__main__":
    sys.exit(main())
