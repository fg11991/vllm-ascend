#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
spec_depth=7
topk="${TREE_TOPK:-1}"
budget="${TREE_BUDGET:-$spec_depth}"
if ! [[ "$topk" =~ ^[1-9][0-9]*$ && "$budget" =~ ^[1-9][0-9]*$ ]]; then
    echo "TREE_TOPK and TREE_BUDGET must be positive integers" >&2
    exit 2
fi
max_budget=$((topk * spec_depth))
if (( budget < spec_depth || budget > max_budget )); then
    echo "TREE_BUDGET must be between $spec_depth and $max_budget for TREE_TOPK=$topk" >&2
    exit 2
fi

# Tree and chain share the draft, allocation and async-scheduling settings.
# See run_chain.sh for the V2 chain control and set request temperature to 0.
export TREE_PORT_PRE_PORT=0
export TREE_PORT_LOG_NAME="${TREE_PORT_LOG_NAME:-tree_topk${topk}_budget${budget}}"
export TREE_PORT_MATCH_CACHE=1
export TREE_PORT_GREEDY_TARGET=1
# The target needs a tree mask; draft-only FA4 remains enabled by run_chain.sh.
export VLLM_ASCEND_FA4_TARGET_ATTN=0
export TREE_PORT_CAPTURE_WIDTH="$((budget + 1))"
export TREE_PORT_ADDITIONAL_CONFIG='{"tree_spec_config":{"enabled":true,"topk":'"$topk"',"budget":'"$budget"',"keep_origin_chain":true}}'
exec bash "$script_dir/run_chain.sh" "$@"
