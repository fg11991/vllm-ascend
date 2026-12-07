# 场景感知校验

场景感知校验由请求提供 target 每轮投机 decode 的 token 上限。上限包含一个 anchor。服务配置 `K=7` 时，`expected_verify_tokens=5` 表示每轮最多一个 anchor 加四个 draft token。drafter 每轮仍按原配置生成七个候选。启用分阶段校验后，请求也可以在 reasoning 阶段使用单独的上限。

## 服务配置

以下是 vLLM v0.30.0 的 Ascend MRV2 服务配置示例。

```json
{
  "scenario_verification_config": {
    "enabled": true,
    "enable_reasoning_phase": false,
    "default_verify_tokens": null,
    "strict_request_validation": false,
    "log_interval": 50
  }
}
```

将该 JSON 传给 `--additional-config`。默认关闭。开启时，`default_verify_tokens=null` 表示允许全宽 `K+1`。也可以指定 `1` 到 `K+1` 的整数作为服务默认值。合法请求整数超过 `K+1` 时默认裁到上限。设置 `strict_request_validation=true` 可改为拒绝超限请求。设置 `log_interval=0` 可关闭 worker 的周期统计。

当前启动准入为 `DP=PP=PCP=DCP=1` 的标准 MRV2、ragged `FULL_DECODE_ONLY`、FIA 或 FA4 target。至少一个实际生成的 decode 图档位须容纳一个 anchor 和一个 draft token。Qwen GDN/GQA 混合模型还需要 `--mamba-cache-mode align`、`1 <= K <= 15` 和至少一个覆盖 `max_num_seqs` 的图档位。FA4 会检查实际 target 和 draft 后端。场景校验与置信度 AV 及 `num_speculative_tokens_per_batch_size` 动态草稿宽度互斥。DSA、SFA 和 Indexer 的稀疏组合暂未开放。

## 请求与回滚

Chat Completions、Completions 和 Responses 均使用顶层字段。在 OpenAI Python SDK 中通过 `extra_body` 传递。

```python
client.chat.completions.create(
    model="qwen",
    messages=[{"role": "user", "content": "Write a CSV parser."}],
    extra_body={"expected_verify_tokens": 5},
)
client.completions.create(
    model="qwen",
    prompt="Write a CSV parser.",
    extra_body={"expected_verify_tokens": 5},
)
client.responses.create(
    model="qwen",
    input="Summarize the tool results.",
    extra_body={"expected_verify_tokens": 3},
)
```

离线 `LLM.generate` 可以传入 `SamplingParams(extra_args={"expected_verify_tokens": 5})`。请求值必须是正整数。开启时，显式 `null`、布尔、浮点、字符串、在 `vllm_xargs` 提交同名字段或为 beam search 提供预算，都会收到带有参数名 `expected_verify_tokens` 的错误。关闭并滚动重启时，可以同时减少 `K` 或移除投机配置。原有 `default_verify_tokens` 和 `expected_verify_tokens` 可原样保留。

## 请求内分阶段校验

将 `scenario_verification_config.enable_reasoning_phase` 设为 `true`。当前分阶段路径使用 DSpark、MRV2 默认异步调度和 `--reasoning-parser qwen3`，需要初始化 tokenizer。HTTP 请求通过顶层字段提供 reasoning 和 final answer 的上限。离线请求通过 `SamplingParams.extra_args` 传同名字段。

```python
client.chat.completions.create(
    model="qwen",
    messages=[{"role": "user", "content": "Find the sum of the first 24 terms of 41, 48, 55, ..."}],
    extra_body={
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_verify_tokens": 5,
        "expected_verify_tokens": 8,
    },
)
```

上例在 `K=7` 时分别验证最多四个和七个 draft token。调度器使用 prompt 和请求模板参数确定初始阶段，在已提交输出中读到 Qwen3 的 reasoning 结束标记后切到 final answer。初始即进入 final answer 的请求使用 final answer 上限。异步调度中已派发的轮次沿用当时的上限。

`reasoning_verify_tokens` 和 `expected_verify_tokens` 可以用于同一服务上的不同请求。如需固定 7/7，请传 `8, 8`。如需固定 4/4，请传 `5, 5`。省略 `expected_verify_tokens` 时，final answer 使用服务默认值。仅传 `expected_verify_tokens` 时沿用原有请求级固定策略。两字段使用相同的正整数和超限处理规则。回滚分阶段功能时，客户端需省略 `reasoning_verify_tokens`。

设置 `VLLM_LOGGING_LEVEL=DEBUG` 可查看 `DSPARK-PHASE-VERIFY` 日志。该日志中的 `scheduled` 按请求列出调度的 draft token 数，宽度扣除了 anchor。

## Qwen3.8-27B 与 DSpark 验收示例

```bash
bash examples/scenario_verification/serve_qwen38_dspark.sh 4,5,6,7 43118 7
python examples/scenario_verification/send_chat_requests.py --q-num 16 --port 43118
```

同一后端可用 `SCENARIO_ENABLED=false` 跑全宽基线，用 `--token-ids-file` 保存两轮 greedy 生成的 token IDs。用 `FA4=1` 切到 FA4 target。用 `PROFILE=1` 启用 torch profiler，产物保存在 `/opt/z00830407/current_profiling/` 下。服务启动后 POST `/start_profile`，发送请求，再 POST `/stop_profile`。

在安装了两份配对权重的四卡环境执行以下用例。缺少权重目录会报错。

```bash
pytest -s tests/e2e/pull_request/four_card/model_runner_v2/test_qwen38_scenario_verification.py
```

用例分别在 FIA 和 FA4 上比较关闭、开启全宽、开启混合预算的同负载输出。混合预算必须在同一次 target step 中记录到裁剪和已执行的 FULL 回放。全批预算为 `1` 时检查 eager 和 greedy token IDs。用例输出各组 TPOT 与吞吐，场景组同时输出实际验证行数、图档位和 FULL 比例。

分阶段用例在一个服务中并发发送 7/7、4/4 和 4/7，检查 4/7 请求的调度宽度从 4 切换到 7，并检查关闭 thinking 的请求使用 final answer 上限。

该用例用于验收 Qwen3.8 + DSpark。EAGLE/EAGLE3、MTP 和 DFlash/DFlash2 的生产放行分别需要对应组合的场景模式验证结果。
