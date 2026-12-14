#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build a private FA4 wheel from the pinned revision, never changing the caller's clone.
set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd)
rev=d2a7bdab8bbf6480b448caec961ffb9f17a09157
mkdir -p "$root/.build"
work=$(mktemp -d "$root/.build/build.XXXXXX")
echo "FA4 build: $work"
if [[ -n ${1:-} ]]; then
    # Offline: export committed files, including the exact Catlass submodule.
    git -C "$1" archive "$rev" | tar xf - -C "$work"
    catlass=$(git -C "$1" rev-parse "$rev:csrc/catlass")
    git -C "$1/csrc/catlass" archive "$catlass" | tar xf - -C "$work/csrc/catlass"
    git -C "$work" init -q
else
    git clone --no-checkout https://github.com/MinghuasLab/flash-attention-npu.git "$work"
    git -C "$work" checkout --detach "$rev"
    git -C "$work" submodule update --init csrc/catlass
fi
cd "$work"
git apply "$root/final-kv-tile.patch"
grep -q '"fa_split.h",' setup.py
test -f csrc/catlass/include/catlass/catlass.hpp
export FLASH_ATTN_BUILD_NPU=910 FLASH_ATTN_BUILD_VERSION=v4 FLASH_ATTN_SKIP_SUBMODULE_INIT=1
export FLASH_ATTN_FORCE_BUILD=TRUE MAX_JOBS=8 FLASH_ATTN_BUILD_JOBS=8
python setup.py build_ext --inplace
python setup.py bdist_wheel
python -m pip install --no-deps --no-index --target "$work/runtime" dist/*.whl
PYTHONPATH="$work/runtime${PYTHONPATH:+:$PYTHONPATH}" python "$root/repro.py"
ln -sfn "$work/runtime" "$root/.build/current"
echo "验证通过，请在 vllm-ascend 仓库中执行 source tools/fa4/use.sh"
