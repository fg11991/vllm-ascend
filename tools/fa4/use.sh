#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Activate the verified build for new processes in this shell.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo '请使用 source tools/fa4/use.sh' >&2
    exit 1
fi

_fa4_activate() {
    local root runtime
    root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || return 1
    if [[ ! -d "$root/.build/current" ]]; then
        bash "$root/rebuild.sh" || return 1
    fi
    runtime=$(cd "$root/.build/current" && pwd -P) || return 1
    if [[ ${PYTHONPATH:-} != "$runtime" && ${PYTHONPATH:-} != "$runtime:"* ]]; then
        export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
    fi
    echo "已启用 FA4 修复版 $runtime"
}
if _fa4_activate; then
    unset -f _fa4_activate
else
    unset -f _fa4_activate
    return 1
fi
