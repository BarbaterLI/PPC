# PPC_NEXT

**文本转语音与内容处理平台** —— 把 TXT / 番茄小说 / 有声书_BALB / 网页文本变成
带章节结构的 MP3，支持并发转换、断点续转、双引擎回退与扩展系统。

PPC 维护两条产品线，功能同构：

| 产品线 | 技术栈 | 获取方式 |
| --- | --- | --- |
| **仓颉版** | 仓颉语言（CJNative 后端），17 个包，264 项单元测试 | GitHub Releases 自包含 dist 包 |
| **Python 版** | Python 3.12 + Typer + Flask | 源码 / pip / Nuitka 构建 |

## 核心能力

- **24 个命令 / 48 个选项**：convert、batch、split、resume、config、doctor、voices……
- **双引擎回退**：EdgeTTS（在线，318 音色）→ Windows TTS（离线兜底）
- **断点续转**：章节级检查点，中断后从断点继续
- **并发模型**：引擎 IO 并发 + 分卷并行，多核全开
- **扩展系统**：`.ppcext.zip` 插件包（balcon / blb2txt / fanqie 随附）
- **手动更新检查**：启动时提示新版本并给出手动升级指引，**绝不自动下载安装**

## 快速开始（仓颉版）

```bash
# 下载 Release 附件 ppc-cangjie-<tag>-linux-x64.zip 后
unzip ppc-cangjie-v12.0.1-cj-pre2-linux-x64.zip
cd ppc-cangjie-*
./run.sh doctor        # 环境自检
./run.sh convert input.txt output.mp3
```

自包含包，无需安装仓颉 SDK。

## 快速开始（Python 版）

```bash
git clone https://github.com/BarbaterLI/PPC
cd PPC
pip install -r requirements.txt
python ppc.py doctor
python ppc.py convert input.txt output.mp3
```

## 产品线选择

- **要单文件部署、无 Python 环境** → 仓颉版 dist 包（Linux x64）
- **要 WebUI / Windows / 二次开发** → Python 版

两条线命令语义一致，`--json` 输出结构一致，脚本可无缝切换。
