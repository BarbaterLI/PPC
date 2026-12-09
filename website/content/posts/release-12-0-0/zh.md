---
title: "v12.0.0：大版本里的五个新能力与三次提速"
date: 2026-09-15
tags: [发布日志, 架构]
excerpt: "整书输出、cast.yml 多角色、ppc.tts.v1 后端协议、ppc doctor 自诊断、段级 Journal 崩溃续传——以及合并快 180 倍的秘密。"
---

**v12.0.0**（2026-09）是条分水岭：三线深度性能优化 + 五项新能力 + 依赖精简。12.x 的「广播剧模式」从这里起步。

## 五个新能力

1. **`ppc convert --book`**：整本零解码装配为单文件有声书，写 ID3v2.4 CTOC + CHAP（章节时间轴 + 内嵌标题），ffprobe / mpv / MusicBee 可读可跳章，产出 `<书名>.book.mp3`
2. **多角色配音 `cast.yml`**：说话人轮次级音色切换，识别覆盖 5 种引号定界符 + 前向标签 + 后向归因 + 破折号 + 代词承接
3. **`ppc.tts.v1` 后端协议**：版本协商 + 能力声明 + 惰性注册表；内置 `openai_http` 后端直连 Kokoro / GPT-SoVITS / F5-TTS 等本地服务，扩展后端自动注册
4. **`ppc doctor`**：14 项独立自诊断，单项异常隔离，失败退出码 1
5. **段级 Journal 崩溃续传**：`.cache/<stem>/journal.json` 逐段记录，命中判断 O(1)，文本/配置变更哈希自动失效

## 三次提速

| 项 | 前 | 后 |
| --- | --- | --- |
| 冷启动 import 模块数 | 380 | **222（−41%）** |
| 同构 MP3 合并 60 段 | 28.7s（pydub） | **0.16s（≈180×）** |
| 每文件读取次数 | 2 次 | **1 次**（编码探测 0 次整读） |

合并提速的原理是纯字节 MP3 帧探测 + 零解码帧拼接——同构 MP3 不再需要解码。副产品：`pydub` / `audioop-lts` 从必需依赖降级为可选 extras `audio`。

## 依赖精简

删掉零消费者的死模块（`src/tracing/` 823 行、`src/scheduler/` 359 行等）与从未导入的依赖（`croniter`、`markdown`），新增 `scripts/find_dead_modules.py` 守护，防止复活。陈旧的根目录 `fanqie/` 副本移除，`extensions/fanqie/` 成为唯一事实源。

从 11.x 升级：配置自动迁移（剥离死段、补元数据），新键 `tts.backend_plugin`、`tts.cast_file` 自动取默认值。

> 想看这版怎么写出来的？[CHANGELOG.md](https://github.com/BarbaterLI/PPC/blob/main/CHANGELOG.md) 有完整记录。
