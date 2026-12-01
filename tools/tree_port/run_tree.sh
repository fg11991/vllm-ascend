#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
topk="${TREE_TOPK:-1}"
budget="${TREE_BUDGET:-7}"
if ! [[ "$topk" =~ ^[1-9][0-9]*$ && "$budget" =~ ^[1-9][0-9]*$ ]] || (( budget < 7 )); then
    echo "TREE_TOPK must be positive and TREE_BUDGET must be at least 7" >&2
    exit 2
fi

# Tree and chain share the draft, allocation and async-scheduling settings.
export TREE_PORT_PRE_PORT=0
export TREE_PORT_LOG_NAME="tree_topk${topk}_budget${budget}"
export TREE_PORT_MATCH_CACHE=1
export TREE_PORT_GREEDY_TARGET=1
# The target needs a tree mask; draft-only FA4 remains enabled by run_chain.sh.
export VLLM_ASCEND_FA4_TARGET_ATTN=0
export TREE_PORT_CAPTURE_WIDTH="$((budget + 1))"
export TREE_PORT_ADDITIONAL_CONFIG='{"tree_spec_config":{"enabled":true,"topk":'"$topk"',"budget":'"$budget"',"keep_origin_chain":true}}'
exec bash "$script_dir/run_chain.sh" "$@"
