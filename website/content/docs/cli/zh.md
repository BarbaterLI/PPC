---
title: "CLI 命令速查"
order: 5
desc: "13 个命令组一览：convert / split / ai / ext / dist / doctor / bench… 常用参数与组合示例。"
---

> 完整参数以 `ppc <command> --help` 为准；`ppc help` 是交互式帮助浏览器，可以逐层翻。

## 命令组一览

| 命令 | 作用 | 常用场景 |
| --- | --- | --- |
| `ppc convert` | 批量转换（核心） | txt → MP3 有声书 |
| `ppc split` | 章节分割 | 长文件切章节、电子书取正文 |
| `ppc batch` | 批量归档 | 整理章节目录 |
| `ppc resume` | 断点续传 | 中断后补缺口 |
| `ppc voices` | 语音枚举 | 挑音色 |
| `ppc config` | 配置查看/修改 | 读写 config.yml |
| `ppc ai` | AI 辅助 | 分配发声人、引号级标注 |
| `ppc ext` | 扩展管理 | 装/卸/列扩展 |
| `ppc dist` | 分布式 | master / node 部署 |
| `ppc webui` | Web 界面 | Flask + Vue3，SSE 实时进度 |
| `ppc help` | 帮助浏览器 | 交互式翻命令文档 |
| `ppc bench` | 性能基线 | 冷启动 / 合并 / IO 三元组 |
| `ppc doctor` | 环境自诊断 | 14 项检查，异常隔离 |

## convert：常用参数

```bash
ppc convert <输入目录> <输出目录> [选项]

--one               # 单文件模式：ppc convert 第1章.txt --one
--resume            # 断点续传（段级缓存 + Journal 崩溃续传）
--book              # 整本成品：输出 <书名>.book.mp3（ID3v2.4 CTOC/CHAP 可跳章）
--book-title "书名"  # 整书元数据标题
--cast cast.yml     # 多角色配音（说话人轮次级音色切换）
--merge-cut         # 按角色池合并请求 + 字幕时间戳切回
--subtitles         # 输出 .srt 字幕
--preset speed|balanced|quality|custom   # 预设
--rate / --volume / --pitch              # 全局韵律（cast 角色值为相对偏移）
```

## ai：LLM 辅助四件套

```bash
ppc ai assign ./novel_chapters \
    --candidate-voices zh-CN-YunxiNeural,zh-CN-XiaoxiaoNeural \
    --save-cast cast.yml      # 自动分配发声人，结果落盘复用
ppc ai annotate ./txt --cast cast.yml        # 引号级标注（默认出预览）
ppc ai annotate ./txt --cast cast.yml --no-preview   # 只预热缓存
ppc ai discover ./novel_chapters              # 纯本地召回候选角色名
ppc ai doctor                                # 离线检查依赖/模型/Key
```

标注结果按章节缓存，重跑不再调 LLM；失败只告警并整章回退正则匹配器，不阻断转换。

## doctor 与 bench

```bash
ppc doctor              # 14 项：Python/依赖/edge-tts/pydub/ffmpeg/配置/
                        # 可写目录/ppc.tts.v1 后端/扩展清单/网络可达性…
ppc doctor --no-network # 跳过联网项（离线环境）
ppc doctor --json       # JSON 结构化输出
                        # 失败退出码 1；单项异常隔离，不中断整体诊断

ppc bench               # 性能基线三元组：冷启动 / 音频合并 / IO 遍数
ppc bench --save        # 落盘保存，作前后对照
```

## dist：分布式

master / node 模式，node 用 HTTP 注册到 master，健康检查 + 负载均衡 + 任务迁移：

```bash
ppc dist node  --host 0.0.0.0 --port 8300 --max-concurrency 8
ppc dist master         # 起调度服务
```

## 环境变量

| 变量 | 作用 |
| --- | --- |
| `PPC_API_TOKEN` / `--api-token` | WebUI `/api/*` 启用 Bearer 鉴权 |
| `PPC_TTS_OPENAI_HTTP_BASE_URL` | openai_http 后端地址（默认 `http://127.0.0.1:8000/v1`） |
| `PPC_TTS_OPENAI_HTTP_API_KEY` | openai_http 后端 Key |
| `PPC_TTS_OPENAI_HTTP_MODEL` | 模型名（默认 `tts-1`） |
| `PPC_TTS_OPENAI_HTTP_TIMEOUT` | 超时秒数（默认 120） |
| `PPC_BALCON` / `PPC_BLB2TXT` | 自定义 balcon / blb2txt 引擎路径（minimal 包用） |

## 开发与测试

```bash
scripts/run_tests.sh               # 全量离线套件（180 个测试文件）
scripts/run_tests.sh tests/smoke   # CLI 冒烟
python -m ruff check src           # lint（0 错误基线）
python -m mypy src                 # 类型检查
python scripts/clean_caches.py --yes   # 清 __pycache__ / .ruff_cache…
```

为什么用 `scripts/run_tests.sh` 而不是直接 `python -m pytest`：某些环境的 EDR / 沙箱会把「一轮删 50 个文件」当批量删除而中止进程，脚本在进程启动前设 `CODEBUDDY_SAFE_DELETE_ENABLED=0` 规避，删的都是 tmp 目录不影响真实数据。
