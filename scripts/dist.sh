#!/bin/bash
# T5.6 打包与目录布局（G5 门：Linux）
# 产出 dist/ppc-cangjie-<ver>-linux-x64.tar.gz：
#   bin/ppc          仓颉 release 二进制
#   lib/             运行时依赖（stdx so + cangjie runtime）
#   run.sh           LD_LIBRARY_PATH 包装器（用户无需自配环境）
#   extensions/      三个内置扩展包（balcon/blb2txt/fanqie）
#   testdata/        黄金语料（doctor 自检与对拍验收用）
#   docs/ LICENSE README.md
# 用法：bash scripts/dist.sh [--minimal]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${ROOT}/dist"
VER="$(date +%Y%m%d)"
NAME="ppc-cangjie-${VER}-linux-x64"
PKG="${OUT}/${NAME}"
STDX="/home/z/my-project/cangjie-stdx/linux_x86_64_cjnative/dynamic/stdx"
RT="/home/z/my-project/cangjie/runtime/lib/linux_x86_64_cjnative"

MINIMAL=0
[[ "${1:-}" == "--minimal" ]] && MINIMAL=1

echo "[dist] 清理旧产物"
rm -rf "${PKG}"
mkdir -p "${PKG}"/{bin,lib,extensions,docs}

echo "[dist] 复制二进制"
cp "${ROOT}/target/release/bin/ppc" "${PKG}/bin/ppc"
chmod +x "${PKG}/bin/ppc"

echo "[dist] 收集运行时库（stdx + cangjie runtime + 标准库 so）"
for so in "${STDX}"/*.so; do cp "${so}" "${PKG}/lib/"; done
cp "${RT}"/*.so "${PKG}/lib/"

echo "[dist] 内置扩展包"
for z in balcon blb2txt fanqie; do
  cp "${ROOT}/testdata/ppcext/${z}.ppcext.zip" "${PKG}/extensions/"
done

echo "[dist] 黄金语料（doctor/对拍）"
mkdir -p "${PKG}/testdata"
cp -r "${ROOT}/testdata/mp3" "${PKG}/testdata/"
cp -r "${ROOT}/testdata/zipgolden" "${PKG}/testdata/"
cp -r "${ROOT}/testdata/encoding" "${PKG}/testdata/" 2>/dev/null || true
cp "${ROOT}"/testdata/*.yml "${PKG}/testdata/" 2>/dev/null || true
cp "${ROOT}"/testdata/*.golden.txt "${PKG}/testdata/" 2>/dev/null || true

echo "[dist] 文档与许可"
cp "${ROOT}/LICENSE" "${PKG}/" 2>/dev/null || true
cp "${ROOT}/README.md" "${PKG}/" 2>/dev/null || true
cp "${ROOT}"/docs/*.md "${PKG}/docs/" 2>/dev/null || true

if [[ "${MINIMAL}" == "1" ]]; then
  echo "[dist] --minimal：去掉黄金语料"
  rm -rf "${PKG}/testdata/mp3"
fi

echo "[dist] 生成 run.sh"
cat > "${PKG}/run.sh" <<'RUNNER'
#!/bin/bash
# ppc（仓颉版）启动包装器：自动定位同目录 lib/ 下的运行库
DIR="$(cd "$(dirname "$0")" && pwd)"
export LD_LIBRARY_PATH="${DIR}/lib:${LD_LIBRARY_PATH:-}"
exec "${DIR}/bin/ppc" "$@"
RUNNER
chmod +x "${PKG}/run.sh"

echo "[dist] 打包 tar.gz"
cd "${OUT}"
tar -czf "${NAME}.tar.gz" "${NAME}"

echo "[dist] 自验：独立环境跑 doctor（临时 HOME 隔离）"
rm -rf /tmp/ppc-dist-verify && mkdir -p /tmp/ppc-dist-verify
if HOME=/tmp/ppc-dist-verify ./"${NAME}"/run.sh doctor >/tmp/ppc-dist-doctor.log 2>&1; then
  echo "[dist] doctor 自验 PASS"
else
  echo "[dist] doctor 自验 FAIL（检查 lib 收集）"
  tail -5 /tmp/ppc-dist-doctor.log
fi

SIZE=$(du -sh "${NAME}.tar.gz" | cut -f1)
echo "[dist] 完成: ${OUT}/${NAME}.tar.gz (${SIZE})"
