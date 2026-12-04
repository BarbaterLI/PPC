# 安装

## 仓颉版（Linux x64 自包含包）

### 1. 下载

打开 [Releases](https://github.com/BarbaterLI/PPC/releases)，选择最新 `-cj` 线版本
（如 `v12.0.1-cj-pre2`），下载：

- `ppc-cangjie-<版本>-linux-x64.zip`（主形态）
- `SHA256SUMS.txt`（完整性校验）
- `<zip>.bundle`（Sigstore 签名，可选验证）

### 2. 校验与验签

```bash
sha256sum -c SHA256SUMS.txt      # 完整性

# 签名验证（可选，需安装 cosign）
cosign verify-blob --bundle ppc-cangjie-*.zip.bundle \
  --certificate-identity-regexp "^https://github.com/BarbaterLI/PPC/" \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  ppc-cangjie-*.zip
```

### 3. 解压与自检

```bash
unzip ppc-cangjie-v12.0.1-cj-pre2-linux-x64.zip
cd ppc-cangjie-v12.0.1-cj-pre2-linux-x64
./run.sh doctor
```

`doctor` 15 项全绿即环境就绪。包内含 `bin/`、`lib/`（仓颉运行时）、
`extensions/`、`testdata/`，**无需安装仓颉 SDK**。

### 4. 全局命令（可选）

```bash
sudo ln -s "$PWD/run.sh" /usr/local/bin/ppc
```

## Python 版

### 依赖

- Python ≥ 3.12
- 网络可访问 Edge TTS 服务（或配置离线引擎）

### 安装

```bash
git clone https://github.com/BarbaterLI/PPC
cd PPC
pip install -r requirements.txt
python ppc.py doctor
```

可选音频组（混格式解码合并）：`pip install -e ".[audio]"`

### Nuitka 本地构建（进阶）

Python 版可用 Nuitka（LLVM/clang 后端）编译为独立程序：

```bash
pip install nuitka ordered-set
python -m nuitka --clang --standalone --include-package=src ppc.py
```

发版用的完整参数见 `.github/workflows/release-python.yml`（main 分支）。

## 升级

PPC **不做自动更新**。启动时的更新检查仅提示新版本并给出手动升级指引，
详见[手动更新机制](update.md)。
