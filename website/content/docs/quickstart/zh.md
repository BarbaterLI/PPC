---
title: "快速开始"
order: 1
desc: "十分钟跑通第一本有声书：安装、config.yml、ppc convert 一条命令出整书。"
---

## PPC 是什么

PPC_NEXT 是**批量 TTS 有声书生产工具**：把大批量 `.txt` 章节文件转成高音质 MP3 有声书。内置 Edge TTS 云端合成（UA/MUID 轮换、熔断、限流、静默重试等风控自适应机制）、章节分割、断点续传、失败隔离、多节点分布式执行、插件扩展体系与 Vue WebUI。

## 环境要求

| 项 | 要求 |
| --- | --- |
| Python | ≥ 3.12（Windows / Linux / macOS） |
| TTS 引擎 | 不需要——Edge TTS 内置，开箱即用 |
| 可选 | `pip install "ppc-next[audio]"`（pydub 音频后端；v12 起同构 MP3 合并不再必需） |

## 三步出第一本书

### 1. 安装

```bash
git clone https://github.com/BarbaterLI/PPC.git
cd PPC
pip install -r requirements.txt
# 源码直跑：python ppc.py --help
```

### 2. 配置

编辑 `config.yml`（首次运行自动从模板生成，全部带注释）：

```yaml
tts:
  voice: zh-CN-YunxiNeural   # 语音模型
  concurrency: 8             # 并发（1-64）
  preset: balanced           # speed | balanced | quality | custom
```

### 3. 转换

```bash
# 批量转换目录内全部 .txt：
ppc convert ./novel_chapters ./audio

# 整本成品（章节时间轴 + 元数据，输出 <书名>.book.mp3，可跳章）：
ppc convert ./novel_chapters ./audio --book --book-title "夜航船"

# 单文件模式：
ppc convert 第1章.txt --one

# 中断后续传：
ppc convert ./novel_chapters ./audio --resume
```

## 多角色配音（推荐体验）

```bash
# LLM 自动分配发声人（OpenAI 兼容端点）：
ppc ai assign ./novel_chapters \
    --candidate-voices zh-CN-YunxiNeural,zh-CN-XiaoxiaoNeural --save-cast cast.yml

# 合成：说话人轮次级音色切换 + 角色池合并 + 字幕：
ppc convert ./novel_chapters ./audio \
    --cast cast.yml --merge-cut --subtitles
```

`--merge-cut` 会把同一角色的多句话合批成一次请求（实测 591 段 4 音色：591 → 98 次请求，省 83%），再按字幕时间戳切回原位。

## 用界面？开 WebUI

```bash
ppc webui    # http://127.0.0.1:5000（Flask + Vue3，SSE 实时进度）
```

## 装完先自检

```bash
ppc doctor    # 14 项环境检查；失败退出码 1
```

正常应全绿，包括「扩展清单 发现 3 个」。

## 下一步

- [安装与部署](/docs/install) —— Nuitka 打包、WebUI 构建、产物自检
- [配置说明](/docs/config) —— config.yml 十大段全解
- [多角色配音](/docs/voices) —— cast.yml 与 AI 标注进阶
- [扩展开发教程](/docs/extensions) —— 给 PPC 写插件
