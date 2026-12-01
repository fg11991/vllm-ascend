#!/usr/bin/env bash
set -euo pipefail

# Run inside wyd_va_030rc2_1028. Select the tested checkout via ASCEND_SRC.
# V2 chain control. Use the same DRAFT_SAMPLE_METHOD as the tree and send requests at temperature 0.
# TREE_PORT_MATCH_CACHE=1 TREE_PORT_GREEDY_TARGET=1 VLLM_ASCEND_FA4_TARGET_ATTN=0 \
#   bash tools/tree_port/run_chain.sh
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ASCEND_SRC="${ASCEND_SRC:-$(cd "$script_dir/../.." && pwd)}"
VLLM_CORE_SRC="${VLLM_CORE_SRC:-/vllm-workspace/vllm}"
MODEL_DIR="${MODEL_DIR:-/opt/models/Qwen3.8-27B}"
DRAFT_DIR="${DRAFT_DIR:-/mnt/models/Qwen3.8-27b-fullvocab-step60000/}"
PORT="${PORT:-45008}"
LOG_DIR="${TREE_PORT_LOG_DIR:-/opt/w00958190/specforge_tmp/logs/tree_port_20261201}"
LOG_NAME="${TREE_PORT_LOG_NAME:-chain}"
MAX_NUM_SEQS=64
SPEC_DEPTH=7
capture_width="${TREE_PORT_CAPTURE_WIDTH:-$((1 + SPEC_DEPTH))}"

# Match the retained post1 server; both experimental arms use the same draft method.
draft_method="${DRAFT_SAMPLE_METHOD:-greedy}"
case "$draft_method" in
    probabilistic|greedy) ;;
    *) echo "DRAFT_SAMPLE_METHOD must be probabilistic or greedy" >&2; exit 2 ;;
esac
capture_sizes="${TREE_PORT_CAPTURE_SIZES:-}"
if [[ -z "$capture_sizes" ]]; then
    capture_sizes="$(seq "$capture_width" "$capture_width" "$((MAX_NUM_SEQS * capture_width))" | paste -sd , -)"
elif ! [[ "$capture_sizes" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]]; then
    echo "TREE_PORT_CAPTURE_SIZES must be a comma-separated list of positive integers" >&2
    exit 2
fi
speculative_config="$(python3 -c 'import json, sys; print(json.dumps({
    "method": "dspark", "model": sys.argv[1], "num_speculative_tokens": int(sys.argv[2]),
    "enable_adaptive_verification": False, "draft_sample_method": sys.argv[3]
}))' "$DRAFT_DIR" "$SPEC_DEPTH" "$draft_method")"
compilation_config='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":['"$capture_sizes"']}'
args=(
    --model "$MODEL_DIR"
    --served-model-name qwen3.8-27b-bare
    --port "$PORT"
    --tensor-parallel-size 4
    --data-parallel-size 1
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-model-len 65536
    --max-num-batched-tokens 4096
    --block-size 128
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}"
    --no-async-scheduling
    --trust-remote-code
    --tokenizer-mode auto
    --tool-call-parser qwen3_coder
    --enable-auto-tool-choice
    --reasoning-parser qwen3
    --allowed-local-media-path /
    --enable-request-id-headers
    --speculative-config "$speculative_config"
    --compilation-config "$compilation_config"
)
if [[ "${TREE_PORT_MATCH_CACHE:-0}" == 1 ]]; then
    # A matched chain control for tree tests needs the same Mamba cache mode.
    args+=(--no-enable-prefix-caching)
fi
if [[ "${TREE_PORT_PRE_PORT:-0}" != 1 ]]; then
    default_additional_config='{"tree_spec_config":{"enabled":false}}'
    args+=(--additional-config "${TREE_PORT_ADDITIONAL_CONFIG:-$default_additional_config}")
fi
if [[ "${TREE_PORT_GREEDY_TARGET:-0}" == 1 ]]; then
    args+=(--override-generation-config '{"temperature":0}')
fi
if [[ -n "${TREE_PORT_PROFILER_DIR:-}" ]]; then
    profiler_config="$(python3 -c 'import json, sys; print(json.dumps({
        "profiler": "torch", "torch_profiler_dir": sys.argv[1], "torch_profiler_with_stack": False
    }))' "$TREE_PORT_PROFILER_DIR")"
    args+=(--profiler-config "$profiler_config")
fi

if [[ "${1:-}" == --print-command ]]; then
    printf '%q ' python3 -m vllm.entrypoints.openai.api_server "${args[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "$LOG_DIR"
log_file="$LOG_DIR/${LOG_NAME}_$(date +%Y%m%d_%H%M%S).log"
ASCEND_TOOLKIT_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh
OMNI_ENV="${OMNI_ENV:-/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/omni_custom_transformer/bin/set_env.bash}"
# Vendor scripts read optional environment variables before defining them.
set +u
source "$ASCEND_TOOLKIT_ENV"
if [[ -f "$OMNI_ENV" ]]; then
    source "$OMNI_ENV"
else
    printf 'Omni vendor environment not found at %s\n' "$OMNI_ENV" | tee -a "$log_file"
fi
set -u
export ASCEND_RT_VISIBLE_DEVICES="${TREE_PORT_DEVICES:-4,5,6,7}"
# The configured environment supplies FA4 unless an operator explicitly selects a source tree.
export PYTHONPATH="$ASCEND_SRC:$VLLM_CORE_SRC${FA4_SRC:+:$FA4_SRC}${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ASCEND_ENABLE_DSPARK_FIA_SINK=2
export model_hook=0 OMP_PROC_BIND=false OMP_NUM_THREADS=100
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-60203}" HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=7200
python3 -m vllm.entrypoints.openai.api_server "${args[@]}" 2>&1 | tee -a "$log_file"
