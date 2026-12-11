# 2026-12-11 DSpark MRV2 TPOT 优化

## 测试条件

基线来自 [034_dspark_dev](https://github.com/fg11991/vllm-ascend/commit/2e610dbe57992d282d6852acd34f39ead8d2e1e3)。使用官方 vLLM Ascend 0.34.0rc1、CANN 9.3、FA4 0.6.0，在 910B3 物理 4–7 卡上运行 TP4。测试模型为 `/opt/models/Qwen3.8-27B` 和 FullVocab step60000 草稿。生产脚本的 OPD 权重与 TP8 需要单独验证。

固定 MRV2、DSpark K7、关闭 AV、probabilistic、temperature 0.8、top_p 0.95、异步调度和 `FULL_DECODE_ONLY`。上限 131072，`max_num_seqs=64`，批次预算 4096。Mamba 使用 align，模型将实际 attention block 调整为 896 token。主模型 16 层和草稿 5 层都选中 FA4，目标与草稿分别捕获 64 个 FULL 图。

压测使用相同的预生成 token IDs、相同种子和 128 个输出 token。五组输入长度与并发组合各跑三轮，采集阶段独立执行。表中数值是各轮统计量的中位数。

## 图重放

- `vllm_ascend/worker/v2/aclgraph_utils.py` 和 `vllm_ascend/worker/v2/spec_decode/dflash/aclgraph.py` 在捕获图的更新任务为空时直接回放。
- `vllm_ascend/worker/v2/spec_decode/dspark/speculator.py` 对真实 DSpark 提案使用同一个判断。已捕获的全 FA4 草稿 FULL 图直接读取设备元数据，回放前仍刷新一次持久 block table。eager、未捕获的图和有更新任务的图沿用原流程。

分离 CPU 等待与设备空档。基线的 24 次 `aclrtSynchronizeEvent` 均位于输出线程，与 48 次 token ID 和计数的 D2H 配对。设备空档根据设备事件区间的并集计算。三段 trace 均取 rank 0，窗口有 24 次输出就绪事件。

| 负载 | 图回放调用 | 事件记录 | 跨流等待 | 设备全空档 |
| --- | ---: | ---: | ---: | ---: |
| 256 输入，C1 | 48 → 48 | 360 → 312 | 168 → 120 | 25.17 → 23.82 ms |
| 256 输入，C16 | 48 → 48 | 360 → 312 | 168 → 120 | 28.91 → 32.82 ms |
| 2048 输入，C8 | 40 → 40 | 3396 → 3358 | 2176 → 2136 | 317.12 → 221.83 ms |

输出线程同步和 D2H 次数均与基线一致。C8 长输入的采样窗口包含 prefill 与 decode 混合步骤，单个窗口记录的空档变化用于定位，端到端收益以未开启 profiler 的三轮结果为准。

| 输入与并发 | P50 TPOT，ms/token | P95 TPOT，ms/token | 输出 tok/s |
| --- | ---: | ---: | ---: |
| 256，C1 | 9.124 → 9.038 | 10.679 → 10.002 | 88.202 → 92.489 |
| 256，C8 | 29.161 → 27.457 | 35.213 → 35.485 | 242.509 → 254.272 |
| 256，C16 | 36.891 → 34.260 | 52.383 → 49.030 | 358.551 → 383.863 |
| 2048，C8 | 42.910 → 42.378 | 54.977 → 54.185 | 157.873 → 161.558 |
| 2048，C16 | 54.414 → 48.827 | 80.528 → 83.474 | 219.582 → 231.144 |

612 条请求在基线和图重放候选均成功，所有计时轮次 prefix cache 命中增量为 0。各组接受率变化在 0.75 个百分点以内。2K C8 的 TTFT P50 为 1076.46 → 884.85 ms，TPOT P50 改善 1.24%。2K C16 的 TPOT P95 上升 3.66%。

聚焦 CPU 测试 72 项通过。包括空图跳过元数据更新、非空图保持原顺序、真实 FULL FA4 草稿提案与 eager/dummy/其他后端的分支判断。

## Markov bias 采样

`vllm_ascend/ops/triton/sample/categorical_sample.py` 将全词表 Markov bias 的加法放入现有的两段 categorical kernel。累加仍使用 FP32，然后按原 logits 类型舍入，再用于采样和 logits cache。广播、不支持的布局和缓存别名仍使用原来的物化路径。

单卡 BF16、词表 248320、与实际 DSpark 相同的跨步 logits stride。四次交替计时的中位数如下。

| 请求数 | eager 每次采样，ms | ACLGraph 每次采样，ms |
| --- | ---: | ---: |
| 1 | 0.473 → 0.376 | 0.113 → 0.093 |
| 8 | 0.488 → 0.380 | 0.150 → 0.119 |
| 16 | 0.494 → 0.383 | 0.182 → 0.137 |

6 项 NPU 回归通过。采样 token、FP32 cache 内容、padding 和广播路径逐值一致。短输入 C1 与 C16 的实际服务 trace 各捕获 24 个验证步。两组都减少 504 次 Cast 和 168 次 Add，分别对应每步 7 个草稿位置的物化开销。categorical kernel 次数保持一致。

| 输入与并发 | 基线 P50 TPOT | 图重放优化 P50 TPOT | 图重放和采样优化 P50 TPOT | 该候选 P95 TPOT |
| --- | ---: | ---: | ---: | ---: |
| 256，C1 | 9.124 | 9.038 | 9.298 | 10.092 |
| 256，C8 | 29.161 | 27.457 | 22.816 | 26.442 |
| 256，C16 | 36.891 | 34.260 | 33.785 | 47.873 |
| 2048，C8 | 42.910 | 42.378 | 37.409 | 48.427 |
| 2048，C16 | 54.414 | 48.827 | 55.990 | 81.588 |

TPOT 单位为 ms/token。组合候选的 612 条请求全部成功。2K C8 的 TTFT P50 为 1076.46 → 900.21 ms，输出吞吐为 157.87 → 180.08 tok/s。2K C16 的 P50 TPOT 上升 2.90%，输出吞吐仍从 219.58 升至 228.30 tok/s。C1 的 P50 波动也应保留在判断中。

采样融合后的单次 2K C8 trace 中，设备未覆盖区间占 26.96%，高于仅图重放优化时的 5.69%。两次窗口的图回放调用数均为 40 次。该窗口的持续时间从 3895.79 降至 3763.09 ms，可归入设备任务的区间也显著缩短。未覆盖区间比例受分母及每步任务分布影响，长输入仍有混合调度开销。

## GDN 布局更新与最终结果

`vllm_ascend/attention/gdn_attn_builder.py` 在纯投机解码的首次构建和布局缓存未命中时复用现有融合刷新内核。内核消费当前缓存模式已解析的物理状态索引，一次写入图缓冲中的索引、query 边界、接受计数和 padding。混合批次、录图阶段以及不符合类型或容量条件的输入沿用原来的构建路径。

310 项 GDN builder CPU 测试通过。真机 rank 0 的 C16 和长输入 C8 各观测到一次新增的 `_cached_decode_kernel` 调用。两组的跨缓存组索引收集和 graph state 内核次数保持一致。固定批形占比高的 trace 中，布局缓存命中本来就会调用同一内核。

| 输入与并发 | 基线 P50 TPOT | 三项优化 P50 TPOT | 三项优化 P95 TPOT | 输出 tok/s，基线 → 三项优化 |
| --- | ---: | ---: | ---: | ---: |
| 256，C1 | 9.124 | 9.097 | 10.163 | 88.202 → 91.117 |
| 256，C8 | 29.161 | 21.858 | 27.947 | 242.509 → 302.338 |
| 256，C16 | 36.891 | 33.362 | 46.889 | 358.551 → 412.647 |
| 2048，C8 | 42.910 | 36.097 | 46.521 | 157.873 → 183.195 |
| 2048，C16 | 54.414 | 50.318 | 71.847 | 219.582 → 243.169 |

TPOT 单位为 ms/token。最终候选 612 条请求全部完成。长输入 C8 的 TPOT P50 降低 15.88%、P95 降低 15.38%，TTFT P50 降低 11.52%。短输入 C1 的 TPOT 中位数基本持平。各阶段包含不同的实际接受轨迹和 batch 布局，因此表中整机变化是组合结果。

## 图模式配置对照

使用最终代码再测 `FULL_AND_PIECEWISE`。解码档位仍为 1–64 个请求，另设 18 个 prefill token 档位，最大档位 4096。服务实际完成 18 个 PIECEWISE 图和 64 个目标 FULL 图的捕获。

| 输入与并发 | P50 TPOT，ms/token | P95 TPOT，ms/token | 输出 tok/s |
| --- | ---: | ---: | ---: |
| 2048，C8 | 36.097 → 30.448 | 46.521 → 40.667 | 183.195 → 204.332 |
| 256，C16 | 33.362 → 26.678 | 46.889 → 38.894 | 412.647 → 476.678 |
| 2048，C16 | 50.318 → 67.045 | 71.847 → 98.809 | 243.169 → 183.119 |

箭头左侧为同一份代码的 `FULL_DECODE_ONLY`，右侧为 PIECEWISE 配置。图捕获时间为 38 → 65 秒，图占用为 1.15 → 2.03 GiB。两次日志均报告 KV cache 1,479,456 token。

长输入 C8 的代表性 trace 中，图回放调用 40 → 495，跨流等待 2136 → 344，设备全空档占比 12.68% → 15.19%。分段图改变了设备任务分布，未采样的端到端数据仍显示该组加速。2K C16 的回退约 33%，因此保留原来的默认图模式。对照配置可在实验目录的 `serve-piecewise-final.sh` 查到，trace 汇总为 `piecewise-vs-full-rank0.json`。

## W8A8 与自适应验证回归

最终源码用原 W8A8 草稿和 AV 配置启动。24 条真实请求全部完成，各返回 128 个 token。主模型和草稿仍走 FA4。一个 50 步窗口内有 47 步发生草稿裁剪，平均计划 53.34 个草稿，准入 33.24 个。44 步执行 FULL 回放，6 步与 prefill 混合。日志为 `dspark-tpot-av-final.log` 和 `dspark-tpot-av-final-smoke.log`。

## 实验记录

日志目录为 `/opt/w00958190/log/`，对应文件包括 `dspark-tpot-focused-cpu.log`、`dspark-tpot-measure-base.log` 和 `dspark-tpot-measure-graphfull-retry.log`。原始 JSON 和 trace 放在 `/opt/w00958190/dspark-034-tpot-1211/`，基线对照为 `base-vs-graphfull-grid.jsonl` 和 `graphfull-retry-trace-vs-base.json`。

采样和 GDN 验证见日志目录下的 `dspark-tpot-markov-op.log`、`dspark-tpot-measure-graph-markov.log`、`dspark-tpot-measure-graph-markov-gdn.log`。四阶段延迟及吞吐原始汇总见实验目录的 `all-code-variants-grid.jsonl`，rank 0 对照见 `graph-markov-rank0.json` 和 `graph-markov-gdn-rank0.json`。

保留的 `measure.sh` 默认生成未开启 profiler 的 TPOT 网格，随后另跑限长采样。每个候选服务先用 ACL 校验逻辑设备到物理 4–7 的映射。

```bash
# 在两个终端分别启动和压测
docker exec -it wyd_va_034rc1_dspark_1210 bash /opt/w00958190/dspark-034-tpot-1211/serve-graph-markov-gdn.sh reproduced
bash /opt/w00958190/dspark-034-tpot-1211/measure.sh reproduced
python3 /opt/w00958190/dspark-034-tpot-1211/compare-grid.py base reproduced
```
