# 2026-12-14 DSpark 从 0.30 迁移到 0.34、TPOT 优化与 FA4 越界修复

在 Ascend 910B3、Qwen3.8-27B、TP4 上，我们把 0.30 的 DSpark 能力接入 0.34 的 Model Runner V2（MRV2），随后优化了每轮解码中反复执行的图回放、采样和状态更新。**2048 token 输入、8 并发时，P50 TPOT 从 42.910 降至 36.097 ms/token，下降 15.88%。** 单并发下基本持平。

最后还定位到一个会让多并发服务偶发崩溃的 FA4 分块缺陷。修复后，现场批次连续 500 次分块均合法。**部署时需要单独启用修复版 FA4**，只更新 vLLM-Ascend 代码不会替换已安装的算子。

| 阶段 | 代码锚点 | 解决的问题 |
| --- | --- | --- |
| 移植 | `sz-v0.30.0.post1` 的 `f85d846e3` → `v0.34.0rc1` 的 `f76408ca5`，集成完成于 [034_dspark_dev 验收提交](https://github.com/fg11991/vllm-ascend/commit/2e610dbe57992d282d6852acd34f39ead8d2e1e3) | 让固定验证、缩词表、W8A8 和自适应验证适配 0.34 |
| 性能 | [a6c6cb65e](https://github.com/fg11991/vllm-ascend/commit/a6c6cb65eacd26fe2813ae168ad0148dc1fa9016) | 在已完成移植的 0.34 上减少每轮解码开销 |
| 正确性 | [3d24cb12a](https://github.com/fg11991/vllm-ascend/commit/3d24cb12a66d01212f849588e7dd7712b2a4207e) | 提供 FA4 复现脚本、源码补丁、重建和启用工具 |

## 一、0.30 的哪些能力迁到了 0.34

0.34 已有 DSpark 的 MRV2 执行流程。迁移时先导入 0.30 新增的 102 个文件，再逐项处理路径变化和上游已经实现的功能。以一轮投机解码为例，草稿模型提出候选，主模型验证候选，下一轮从实际接受的位置继续。迁移最重要的是让**词表 ID、验证长度和缓存状态**在这三步中保持一致。

| 模块 | 迁入的能力与 0.34 的处理 | 关键代码 |
| --- | --- | --- |
| 草稿模型与缩词表 | 检查 `d2t` 映射的范围及顺序。64K 草稿未携带独立 LM head 权重时，从目标词表选取对应行。验证前把草稿 logits 展开到目标词表。全词表草稿跳过这套映射 | [模型加载](../vllm_ascend/models/qwen3_dspark.py)、[词表映射](../vllm_ascend/worker/v2/spec_decode/vocab_mapping.py)、[Triton 展开](../vllm_ascend/ops/triton/spec_decode/expand_draft_logits.py) |
| W8A8 草稿 | 适配 ModelSlim 权重名和打包格式。各层都支持动态 W8A8 时合并上下文 K/V 投影，混合量化保留逐层计算 | [草稿投影](../vllm_ascend/patch/worker/patch_qwen3_dflash.py) |
| 注意力与 KV 缓存 | 主模型可启用因果 FA4，并行草稿可选非因果 FA4 或 FIA Sink。混合缓存保持原物理页布局，读取时按真实跨度映射页号，避免重排 K/V 后写到其他缓存组 | [FA4](../vllm_ascend/attention/fa4_v1.py)、[后端选择](../vllm_ascend/platform.py)、[页表映射与约束](adaptive_verify/issue_34_fa4.md) |
| Gated DeltaNet（GDN） | 接入 D-Cut 卷积、D-Cut GDN 和旧版 GDN 三个算子，按真实状态行跨度寻址。未启用 D-Cut 时，按配置的最大验证宽度 `K+1` 选后端，至多 8 个位置走 FLA，9–16 个位置走 legacy | [后端选择](../vllm_ascend/ops/gdn_recurrent.py)、[状态更新](../vllm_ascend/attention/gdn.py)、[跨度问题](adaptive_verify/issue_35_dcut_state_stride.md) |
| 自适应验证（AV） | 复用 0.34 的预算管理、设备端分配和变长整图。Ascend 侧修正非有限置信度，异步统计裁剪情况，并在批次缩小时清除失效行 | [AV 管理器](../vllm_ascend/worker/v2/spec_decode/dspark/adaptive_verification.py)、[AV 使用说明](adaptive_verify/README.md) |

**为什么要保留上轮状态？** 假设请求上一轮接受了 4 个位置，本轮 AV 将它的草稿预算裁到 0。它仍需保留一个主模型验证位置，且要读取上轮已接受的状态。若用本轮长度去截断上轮状态索引，下一轮就会从错误位置继续。0.34 已保留这项跨轮语义，移植时沿用它，并让 padding 行跳过真实状态写入。

### 哪些旧逻辑没有照搬

- 只接入 MRV2，移除对旧 proposer 和 runner 切换补丁的依赖。并行草稿能力改读 `speculator_config.parallel_drafting`，LM head TP 大小为 1 时按未切分处理。图捕获期间绑定实际 NPU stream，退出时恢复原绑定。见 [MRV2 图适配](../vllm_ascend/worker/v2/utils.py)。
- 保留原生 `torch_npu.npu_top_k_top_p` 和 0.34 的 GDN 索引、元数据融合内核。对带跨度的 KV，实测原生 FIA 能直接回放，避免显式复制整份缓存。
- 缩词表按目标词表分块，仅在对应区间内查找保留的 token。单卡 BF16、32 行、64000 → 248320 的图回放微基准中，`index_copy_` 为 1.127 ms，有界展开为 0.073 ms。下面的全词表压测不经过这条路径。

**移植验收结果**来自官方 0.34 RC1 环境，CPU 测试 1482 项通过、2 项跳过，CANN 9.3 算子回归 214 项通过。Base 固定验证和 W8A8 自适应验证分别通过 16 路并发，后者还通过图像问答。详见[迁移记录](../adaptation_docs/2026-12-10_DSpark移植到034进展.md)。

## 二、TPOT 为什么会下降

TPOT 衡量首个 token 之后，平均每生成一个 token 需要多久。例如，一轮验证耗时 48 ms，最终输出 3 个 token，每个 token 分摊 16 ms。接受更多草稿或缩短每轮耗时，都能降低 TPOT。这次固定 `K=7`，保留相同的接受算法，主要缩短一轮耗时。

### 1. FA4 图回放减少跨流等待

原来主模型和草稿图即使没有需要更新的任务，也会解析任务、记录事件并等待更新流。现在任务列表为空就直接回放。对已捕获、全部采用 FA4 且无更新任务的草稿 FULL 图，真实提案复用设备元数据，回放前仍刷新一次持久化 block table，确保读到本轮 KV 页。

短输入下，单并发和 16 并发的采样窗口各有 24 个验证步。图回放次数均保持 48 次，事件记录从 360 降至 312，跨流等待从 168 降至 120。平均每步各少 2 次，输出拷贝次数不变。

代码见[主模型图管理器](../vllm_ascend/worker/v2/aclgraph_utils.py)、[草稿图管理器](../vllm_ascend/worker/v2/spec_decode/dflash/aclgraph.py)和 [DSpark 提案](../vllm_ascend/worker/v2/spec_decode/dspark/speculator.py)。

### 2. 把 Markov bias 加法并入采样

原来每个草稿位置都要先算 `(logits.float() + bias.float()).to(logits.dtype)`，再由采样内核读取结果。词表为 248320 时，每个位置都要处理整张词表。现在两个采样阶段在加载所需 logits 时直接加 bias，保留 FP32 加法、原精度舍入和缓存语义。广播、特殊布局或缓存与输入共用存储时仍走原路径。

短输入的 24 步 trace 中少了 504 次 Cast 和 168 次 Add，恰好是每步 `7 × (3 Cast + 1 Add) = 28` 次独立操作。单卡 8 请求图回放中，每次采样从 0.150 降至 0.119 ms。见 [categorical_sample.py](../vllm_ascend/ops/triton/sample/categorical_sample.py) 的 `_load_logits` 和 `_can_inline_bias`。

### 3. GDN 首次构建和布局变化时也能融合写入

布局缓存命中时，0.34 已能用一次内核调用刷新图缓冲。我们把这条路径扩展到满足条件的纯投机解码首建和缓存未命中场景，将物理状态索引、query 边界、接受计数和 padding 一次写入。混合批次、录图和容量或类型不满足条件时仍走通用路径。见 [GDN 元数据构建](../vllm_ascend/attention/gdn_attn_builder.py) 的 `_materialize_cached_spec_decode`。

### 逐步叠加后的整机表现

Qwen3.8-27B + FullVocab step60000，910B3 TP4、CANN 9.3、FA4 0.6.0。固定 K7，关闭 AV，使用异步调度和 `FULL_DECODE_ONLY`，每批预算 4096 token。每请求输出 128 token，每组跑三轮，取各轮 P50 的中位数。下表单位均为 ms/token。

| 输入 token | 并发 | 0.34 移植基线 | 加图回放优化 | 再加采样融合 | 再加 GDN 融合 | 最终降幅 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 1 | 9.124 | 9.038 | 9.298 | 9.097 | 0.30% |
| 256 | 8 | 29.161 | 27.457 | 22.816 | 21.858 | **25.04%** |
| 256 | 16 | 36.891 | 34.260 | 33.785 | 33.362 | 9.57% |
| 2048 | 8 | 42.910 | 42.378 | 37.409 | 36.097 | **15.88%** |
| 2048 | 16 | 54.414 | 48.827 | 55.990 | 50.318 | 7.53% |

8 并发的两组测试中，加入采样融合这一步降幅最大。256 输入时草稿接受率仅从 25.789% 变为 25.814%，很难解释 25.04% 的 TPOT 降幅。2048 输入时输出吞吐从 157.873 升至 183.195 tok/s。

单项贡献需要谨慎解读。2048 输入、16 并发时，加入采样融合后 P50 一度回升到 55.990 ms。长输入 8 并发的 trace 中也只观察到一次新增的 GDN 融合调用。每阶段的实际接受轨迹和批次组合不同，不能把相邻列的全部差值归给某一个内核。另测分段图时，2048 输入、16 并发回退约 33%，因此保留原图模式。详见[分阶段性能记录](../adaptation_docs/2026-12-11_DSparkTPOT优化.md)。

## 三、为什么服务跑了很久才报 AIVector 错误

现场出现 `fftsplus aivector error`、`0x800000` 和非法 GM 地址。独立脚本只加载 FA4 就能复现，故障 PC 偏移同为 `0x10b10`，`fixp_error0=0x6000019`。问题出在 FA4 分配 split-KV 任务的逻辑，移植基线与 TPOT 优化版都使用了这条路径。

### 用现场批次看最后一个核

8 个请求已计算的长度为 `[1758, 1830, 1391, 842, 420, 375, 1396, 312]`。每个请求验证 7 个草稿位置加 1 个额外位置，KV 长度各加 8。每张卡有 6 个 query 头、1 个 KV 头，头维度 256。FA4 把同一请求的 KV 分给多个核并行计算，再合并各块的注意力结果。

这批数据只需要 13 个核。核号从 0 开始，第 12 号核已经处理完第 7 行，也就是最后一个请求。

| 时刻 | 原始分块 | 修复后 |
| --- | --- | --- |
| 核 12 完成最后一个不满的 KV 块 | `advanceCounters()` 把行号从 7 推到 8，循环继续 | 发现行号已等于批大小，调用 `finishBatch(12)` 并退出 |
| 核 13 开始取任务 | 越界读第 8 行的长度，本次分配到行 8–10 | `needCoreNum=13`，核 13–19 空闲 |
| 设备执行 | 本次 `needCoreNum=0`，空闲核屏蔽失效，最大行号达到 16 | 最大行号 7，所有活跃核均在合法范围 |

越界读到的值受相邻内存影响。若游标跳过 8，后续的相等判断无法收尾。设备就可能根据不存在的请求行计算地址，最终在写回 split-LSE 中间结果时访问未映射的显存。**分块越界可能每次发生，设备异常却只在部分内存布局下暴露。** 这解释了为什么旧版能连续完成 646 条请求，仍无法通过定向复现。

### 修复位置和版本选择

在 [FA4 的 fa_split.h](https://github.com/MinghuasLab/flash-attention-npu/blob/d2a7bdab8bbf6480b448caec961ffb9f17a09157/csrc/ascend910/flash_attn_npu_4/fa_split.h#L258) 中，给 `fillCoreInfoForFlashDecode()` 最后一次推进计数器补上退出判断。

```cpp
advanceCounters();
if (nowBIdx == ctx.batch_size) {
    finishBatch(coreIdx);
    break;
}
```

`finishBatch` 写入最后一个有效分块的边界，并把活跃核数设为 `coreIdx + 1`。Host 和 AICPU 共用这个头文件，重新编译时两边都要更新。构建脚本固定使用 `d2a7bda`，其 `setup.py` 已将该头文件列为 AICPU 依赖。

这里要区分两种故障。旧分叉 `64a5652` 按最大 KV 容量估算临时空间，曾尝试额外分配 10.68 GiB 并 OOM。官方 `v0.6.0` 改为按核数和 KV 组数限制分块工作空间，但仍缺上面的退出判断。`v0.6.0` 与 `d2a7bda` 仅有两份 README 的差异，**单独切换到官方标签不能保证消除越界**。两版 wheel 都可能显示 0.6.0，应检查分块结果。

### 在自己的环境验证

在已配置 CANN、PyTorch、torch-npu 的 Ascend 910 环境中，从本仓库根目录逐条执行。无需模型权重。首次启用会联网拉取 FA4 和 Catlass，编译使用本机的 CANN 工具链。离线机器可参考[本地克隆重建步骤](../adaptation_docs/2026-12-14_FA4修复包部署与源码重建指南.md)。

```bash
# 只检查分块。复现异常时返回 10，未命中目标路径时返回 2。
python tools/fa4/repro.py

# 首次构建并验证，后续复用。仅对当前终端新启动的进程生效。
source tools/fa4/use.sh
python tools/fa4/repro.py
```

[复现脚本](../tools/fa4/repro.py)默认只读取元数据。[启用脚本](../tools/fa4/use.sh)首次调用[重建脚本](../tools/fa4/rebuild.sh)应用[补丁](../tools/fa4/final-kv-tile.patch)，不覆盖系统安装。已有服务需要在启用后的终端重新启动。仅在独占空闲卡上使用 `--kernel` 下发真实 attention，故障版可能使进程异常退出，后续验证必须另起进程。

### 修复前后的实测结果

- **二进制对照**采用同一 `d2a7bda` 源码构建两版。现场批次的越界次数从 500/500 降到 0/500。原版独立进程退出 134，报 `aclrtRecordEvent ... 507015`。修复版连续三次正常返回。五组尾值下，BF16 split-KV 与不分块参考输出的最大绝对差均为 0.0020。服务继续使用 `num_splits=0`。
- **服务回归**的两组测试均用 `a6c6cb65e` 的模型执行代码，8 并发持续发压 28 分钟，固定 seed 72，输入 128–4096 token，输出 512–2048 token，每批预算 8192 token。此处比较已安装 FA4 与修复构建。负载与第二节的短输出实验不同，两张表的绝对延迟不可直接比较。

| 指标 | 已安装 FA4 | 修复版 FA4 |
| --- | ---: | ---: |
| 完成请求 / 失败 | 646 / 0 | 674 / 0 |
| TPOT P50 / P95（ms/token） | 16.67 / 21.17 | 16.32 / 18.69 |
| TTFT P50 / P95（ms） | 332.57 / 844.40 | 317.65 / 744.10 |
| 输出吞吐（tok/s） | 453.6 | 473.6 |

修复版服务日志中 `aivector`、`507011`、`507015` 和 `Model execution failed` 均为 0 次。单轮对照未观察到性能退化。退出判断的作用是保证分块合法，不能据此把整机吞吐波动归为补丁加速。上述结论限于本次 910B3 TP4 与测试权重，未覆盖生产 OPD 权重或 TP8。
