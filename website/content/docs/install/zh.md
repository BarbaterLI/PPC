---
title: "安装与部署"
order: 2
desc: "依赖安装、Nuitka standalone 打包、WebUI 构建与产物自检清单。"
---

## 源码运行（推荐起步）

```bash
git clone https://github.com/BarbaterLI/PPC.git
cd PPC
pip install -r requirements.txt
python ppc.py --help          # 或装为包后直接 ppc --help
```

要求 Python ≥ 3.12，Windows / Linux / macOS 三平台。

可选 extras：`pip install "ppc-next[audio]"` 装 pydub 音频后端——v12 起同构 MP3 合并走零解码快路由，不再必需。

## 首次运行

首次运行会在可执行文件同级目录自动生成带注释的 `config.yml`。改三处就能开工：`tts.voice`（音色）、`tts.concurrency`（并发）、`tts.preset`（预设）。

## Nuitka standalone 打包（Windows）

```powershell
pip install nuitka

# 带 WebUI 时先构建前端（顺序不能反，否则主项目报 failed to resolve import）：
cd webui\WebUI-Vue\WinUI-Web-Library; npm ci; npm run build; cd ..\..
cd webui\WebUI-Vue; npm ci; npm run build; cd ..\..

# 打包：
.\scripts\build_exe.ps1 -DryRun      # 先看要执行的命令
.\scripts\build_exe.ps1 -Clean       # 编译 → compiled_output\ppc.dist\
.\scripts\build_exe.ps1 -OneFile     # 单文件版（启动稍慢）
.\scripts\build_exe.ps1 -NoLto       # 编译更快、产物略慢
.\scripts\build_exe.ps1 -Minimal     # 不带 balcon/blb2txt（省 13MB）
.\scripts\build_exe.ps1 -Jobs 8      # 限制并发
```

版本号与时间戳自动取自 `src/version.py`，无需手改。若提示「未对文件进行数字签名」：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 为什么不要手写裸 nuitka 命令

三类静态分析看不见的依赖，漏一个就是「编译成功、运行报错」：

| 依赖 | 漏了会怎样 |
| --- | --- |
| `--include-package-data=src` | 丢 `config_template.yml`（首次运行无法生成配置）与 `help_commands.json`（`--help` 降级） |
| `--include-package=ruamel.yaml` | YAML 回退 `yaml.dump`，**config.yml 所有注释被抹掉** |
| `rich._unicode_data` | rich 13.x 按动态名字导入；脚本会按实际安装自动判断 |

### 哪些目录要随包

| 目录 | 体积 | 缺了会怎样 |
| --- | --- | --- |
| `webui/WebUI-Vue/dist` | ~1 MB | `/webui` 全部 404 |
| `extensions/` | 230 KB | 三个内置扩展消失（**核心 edge-tts 转换不受影响**） |
| `balcon/` | 1.9 MB | balcon 后端报「未找到 balcon.exe」 |
| `blb2txt/` | 11 MB | `split` 的 34 种电子书格式抽取不可用 |

`--Minimal` 只跳过后两项；可用环境变量 `PPC_BALCON` / `PPC_BLB2TXT` 指向自放的引擎。注意 **不打包 `*.ppcext.zip`**——目录与 zip 是同一内容的两种形式，dist 里再带 zip 纯属重复。

### 产物自检

```bash
cd compiled_output/ppc.dist
./ppc.exe --version            # 正式版本号
./ppc.exe doctor --no-network  # 14 项应全正常
```

验收标准：把 `extensions/`、`balcon/`、`blb2txt/` 全移走再跑 doctor，应显示「扩展清单 发现 0 个」且 14 项正常——证明它们是可选增强，缺了不致命。

## CI 自动发布

`.github/workflows/release-python.yml`：ubuntu-latest + Python 3.12 + Nuitka（LLVM/clang 后端）自动构建、冒烟测试、打包、**Sigstore（cosign keyless）签名**、创建 Release 并上传附件。打 tag 即发布。

## 常见安装问题

| 症状 | 处理 |
| --- | --- |
| `pip install` 失败 | 确认 Python ≥ 3.12；公司网络换镜像源 |
| 首次运行没生成 config.yml | 用的是裸 nuitka 产物，缺 `--include-package-data=src`，用官方脚本重打 |
| WebUI 打不开（404） | dist 包里缺 `webui/WebUI-Vue/dist`，先构建前端再打包 |
| Windows 下测试大批 ERROR | EDR 拦批量删除，用 `scripts/run_tests.sh`（见[CLI 速查](/docs/cli)） |
