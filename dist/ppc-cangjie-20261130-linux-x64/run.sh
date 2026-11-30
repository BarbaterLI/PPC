#!/bin/bash
# ppc（仓颉版）启动包装器：自动定位同目录 lib/ 下的运行库
DIR="$(cd "$(dirname "$0")" && pwd)"
export LD_LIBRARY_PATH="${DIR}/lib:${LD_LIBRARY_PATH:-}"
exec "${DIR}/bin/ppc" "$@"
