# 2026-12-16 DSpark自适应校验TPOT优化

在 910B3 后四卡上，0.34 的 DSpark K7 开启 AV 后，FullVocab 主测（2048 输入、128 输出、并发 8）的 P50 TPOT 从 **40.29 降到 36.19 ms/token**，下降 **10.17%**。12 轮配对中 11 轮更快，7 轮降幅超过 10%。同组 TTFT P50 从 975 降到 901 ms，按计划草稿总数计算的接受比例从 24.19% 变为 24.00%。

## 同配置对照

基线为 [codex/034-dspark-tpot 的 3ba839111](https://github.com/fg11991/vllm-ascend/commit/3ba839111b463e012317be45ecb88f1da8284aab)，优化版为 15adb7a9c。两边均启用 AV，不改置信度、预算分配、采样算法或权重。使用 vLLM 0.34.0、vLLM Ascend 0.34.0rc1、CANN 9.3、修复版 FA4 0.6.0、Qwen3.8-27B、FullVocab step60000、TP4、异步调度、FULL_DECODE_ONLY、131072 上下文、64 请求上限和 4096 批次预算。

每版两次独立启动，共四组输入，每组三轮。双方复用相同的 token IDs，temperature 0.8、top_p 0.95、seed 72。每轮预热后测 48 条请求（并发 1 测 12 条），各版共 2448 条，全部完成且前缀缓存命中增量为零。TPOT 取首末非空流式输出间隔除以 127。表中先逐轮计算统计量，再跨轮取中位数。Profiler 单独运行。

| 输入 / 并发 | P50 TPOT，ms/token | 降幅 | P95 TPOT，ms/token | 输出 tok/s |
| --- | ---: | ---: | ---: | ---: |
| 2048 / 8 | 40.29 → 36.19 | 10.17% | 54.45 → 47.49 | 165.75 → 183.69 |
| 2048 / 16 | 59.45 → 54.86 | 7.73% | 87.12 → 82.51 | 209.34 → 226.95 |
| 256 / 1 | 10.39 → 9.68 | 6.81% | 11.83 → 10.89 | 81.64 → 87.34 |
| 256 / 8 | 26.02 → 23.29 | 10.50% | 32.29 → 28.90 | 269.17 → 292.88 |
| 256 / 16 | 36.75 → 33.95 | 7.62% | 52.64 → 49.63 | 365.14 → 381.35 |

四批主测的 P50 降幅分别为 12.67%、12.76%、7.83%、11.85%。汇总值刚过 10%，有一轮慢约 2%。端到端结果包含其他请求插入的 prefill，不能直接外推到纯解码或 TP8。

## 改动和回退

- `vllm_ascend/envs.py` 在 `VLLM_ASCEND_ENABLE_DSPARK_FIA_SINK=2` 时默认跳过 FA4 AV 的 CPU 长度快照。`vllm_ascend/worker/v2/model_runner.py` 仍检查实际后端、因果模式、并行和卸载配置。设置 `VLLM_ASCEND_FA4_AV_SKIP_CPU_LENGTH_SYNC=0` 可恢复快照。
- 同一 runner 在 AV 重分配草稿时直接使用管理器写出的设备查询边界和 logits 偏移，省掉两次临时布局上传。FIA 仍执行自己的边界校正与补齐。
- `vllm_ascend/attention/gdn_attn_builder.py` 仅对 DCUT 混合批次中连续排在前面的验证请求标记总长度。AV 可在这些请求间重新分配草稿，每条请求仍按设备边界计算。`vllm_ascend/attention/gdn.py` 用连续切片拆分 QKV 和门控，直接写回两段输出。交错批次保留索引路径。
- 回退 GDN 可使用中间提交 50ef820d1。完整回退使用基线 3ba839111。

## 验证与边界

- 两段包含 336 次 GDN 调用的 rank 0 混合负载 trace（C1、G2）中，`aten::index_select` 从 1490 降到 50，`aten::index_copy_` 从 480 降到 0。另用 P2 校验服务在同次前向中比较切片与原索引结果，四个 rank 合计 11712 次逐层检查通过，包括 QKV、门控和输出。AV 准入数、查询边界、logits 偏移和序列长度通过断言。
- CPU 回归 892 项通过、1 项跳过。单测覆盖 `tests/ut/worker/test_model_runner_v2.py`、`tests/ut/test_envs.py`、`tests/ut/ops/test_gdn_{attn_builder,mixed_batch}.py` 等。跳过项为当前核心缺少的固定 token 评分接口。
- 16 条定向复制和 8 条基础算术检查两版均通过。12 条多算式题基线两次为 8、7 条正确，优化版均为 8 条。开放式贪心输出跨启动不逐 token 一致，基线自身也可复现。上述小样本不足以证明模型精度等价。
- W8A8 缩词表草稿另用 32768 上下文和 16 请求上限。2048 / 8 六轮 P50 从 36.41 降到 33.61（7.69%），2048 / 16 三轮从 62.18 降到 54.86（11.77%），256 / 16 三轮从 34.91 降到 29.26（16.19%）。2048 / 16 的 TTFT P50 从 1609 升到 1683 ms。
- 仅消除长度同步并去除临时上传时，主测六轮下降 6.98%。该版本再用分段图，主测三轮反而上升 16.78%。在 GDN 版本叠加 NZ 权重或把批次预算提高到 8192，主测六轮相对原基线分别下降 6.69%、4.81%，均未设为默认。

## 额外实验

高并发场景可以单独试 `OMP_NUM_THREADS=1`。相对 8 线程原基线，优化版加单线程（L2/L3）在 2048 / 16 的 P50 从 59.85 降到 49.79 ms/token，六轮下降 16.81%。其中第一批下降 20.25%，两批合并未达到 20%。2048 / 8 只下降 7.21%，因此保留原来的 8 线程。

另一次重启复跑相同两批输入（J2/J3）时，小请求图开关在后端初始化前判断，没有生效。仍用原来 28 张目标图，主测相对 A2/A3 下降 4.25%。改为按已选后端判断后（K2/K3），额外捕获 19 张小请求图，主测相对 A2/A3 下降 6.33%。这项改动未合入，独立复跑也说明收益会随启动和批次变化。

## 复测

容器 `wyd_va_034rc1_dspark_1210` 的 `/opt/w00958190/dspark-av-tpot-1215/` 保留了启动脚本 `serve.sh`、`w8.sh`、设备映射检查 `verify.py`、数据 `benchmark-token-ids.json`、客户端 `run-grid.py` 和各轮 JSON。服务和压测日志位于 `/opt/w00958190/log/av1215-*.log`。FullVocab 基线编号 A2–A5，优化版 G2–G5，分别用偏移 65536、131072、196608、262144。W8A8 基线 W1/W2，优化版 X1/X2。

在空闲的同配置环境中，从实验目录执行 `bash serve.sh Gfresh`，另一个终端运行 `bash grid.sh Gfresh 65536`。A 开头选择基线，G 开头选择优化版。两个版本分开启动，不与现有服务抢卡。比较时保持提示、请求数、预热和偏移一致。

在其他环境复测时，主模型和草稿路径按实际权重替换。先确认设备映射，环境变量中的 0–3 只适用于已隔离并映射到物理 4–7 卡的上述容器。两版使用同一份修复版 FA4，见 `adaptation_docs/2026-12-14_FA4修复包部署与源码重建指南.md`。

```bash
export VLLM_ASCEND_ENABLE_DSPARK_FIA_SINK=2 VLLM_ASCEND_FA4_TARGET_ATTN=1
export HCCL_OP_EXPANSION_MODE=AIV OMP_NUM_THREADS=8
unset VLLM_ASCEND_FA4_AV_SKIP_CPU_LENGTH_SYNC
```

保持 `speculative_config` 的 `method=dspark`、`num_speculative_tokens=7`、`draft_sample_method=probabilistic` 和 `enable_adaptive_verification=true`。核对日志中目标 16 层和草稿 5 层选择 FA4，并确认 `trimmed_steps` 非零、`conf_moved` 持续变化。
