---
title: "多角色配音"
order: 4
desc: "cast.yml 写法、角色级韵律偏移、LLM 分配发声人与引号级标注实战。"
---

## 最小可用的 cast.yml

```yaml
narrator: zh-CN-XiaoxiaoNeural   # 旁白
default: zh-CN-YunxiNeural       # 未入表角色的兜底
roles:
  风小小:
    voice: zh-CN-XiaoyiNeural    # 简写：只配音色
```

用法：`ppc convert ./novel_chapters ./audio --cast cast.yml`（或配置 `tts.cast_file`）。

识别是**说话人轮次级**的：覆盖 5 种引号定界符（`“”「」『』""''`）、前向标签（`李明：`）、后向归因（`”，李明笑道`）、破折号（`——李明：`）、代词承接、连续引号继承；角色名最长匹配 + CJK 负向后顾（`小李` 不会误命中 `李`）。

## 角色级语速/音调/音量：偏移语义

```yaml
roles:
  杨砚:
    voice: zh-CN-YunxiNeural
    rate: "+15%"      # 全局 +10% 时最终为 +25%
    pitch: "-20Hz"    # 全局 +0Hz 时最终为 -20Hz
  姜礼:
    voice: zh-CN-YunyangNeural
    volume: "-10%"    # 内心独白轻一点
```

三条规则：

1. **配的是相对全局的偏移**，最终值 = `tts.rate`（或 `--rate`）+ 角色偏移，再夹到合法范围（语速/音量 ±100%，音调 ±100Hz）。这样「整本调快 10%」的全局调整仍生效，角色相对快慢不丢。
2. **同一音色但韵律不同的角色不会合进同一批**——合并以 `(音色, 语速, 音调, 音量)` 为分组键，否则一次请求只有一个 prosody 必然串音。
3. 校验严格：`rate: 快`、拼错键名（`speed:`）、缺 `voice` 直接报错并指出位置。

`aliases` 只喂给标注模型做归一（如「太白金星」→ 李长），**不改正文一个字**：

```yaml
aliases:
  太白金星: 李长
```

## LLM 自动分配发声人

```bash
# 先看候选名单（纯本地，不调 LLM）：
ppc ai discover ./novel_chapters

# 自动分配（OpenAI 兼容端点），结果落盘复用：
ppc ai assign ./novel_chapters \
    --candidate-voices zh-CN-YunxiNeural,zh-CN-XiaoxiaoNeural \
    --save-cast cast.yml
```

注意：`--save-cast` 指向已存在文件时必须加 `--force`，不会静默覆盖你手写的 cast.yml。

## AI 引号级标注

正则匹配器靠「人名 + 冒号」推断说话人，遇到「引号在前、归属在后」「连续引号换人」「整段内心独白」容易串音。`ppc ai annotate` 逐引号判定，**实测 20 章 633 个引号只需 1 次调用**：

```bash
# 标注 + 出预览（不合成），人工过目再决定：
ppc ai annotate ./txt --cast cast.yml

# 只预热缓存：
ppc ai annotate ./txt --cast cast.yml --no-preview

# 之后照常合成（结果按章节缓存，重跑不再调 LLM）：
ppc convert ./txt ./out --cast cast.yml --merge-cut --subtitles \
    --strip-attribution --keep-segment-cache
```

要点：

- 模型只输出游程 `[[起,止,"角色名"],…]`，不复述正文（数组格式漏 19/727 项会导致整体错位，游程可校验无缝覆盖）
- 多章合并成一次请求（上限 30 万字输入 / 6 万字输出），超出自动切批；整批不合格自动拆单章重试
- **缓存键含「角色名 + 别名」指纹**：改 cast 后旧标注自动作废重标，避免已删角色被静默降级到 `default` 音色
- 失败（无 key / 网络 / JSON 非法）只告警，整章回退正则匹配器，绝不阻断转换
- `--strip-attribution` 剥掉「李明说道：」这类纯归属语；`mode: verb` 额外修剪句尾言说动词、保留动作描写
- 纯标点引号（`“……”`）自动并入相邻轮次——否则 Edge TTS 返回 `NoAudioReceived` 整章失败

## 角色池合并（--merge-cut）

把同一角色的全部片段汇成一个池，每批一次普通 TTS 请求，合成后按 `SentenceBoundary` 时间戳切回、按原始下标排序还原原文顺序。实测《女娲成长日记》前 20 章 591 段 4 音色：**591 → 98 次请求（省 83%）**。单批上限是可配置硬约束（`max_merge_chars` 默认 1300 字，即单请求 ≈4096 字节传输上限）。

四条安全线：句级对齐漂移回退逐片段；首段前导静音从 0 切；叠帧 50ms 统一以下一片起点为准；批内 all-or-nothing。**不使用 SSML、不跨角色合并**（实测服务端拒绝单 SSML 多 `<voice>`）。

## 试听与抽查

- 单章试听先确认音色命中：`ppc ai annotate --no-preview` 后看 `其他:*` 汇总——未入表角色会列前 8 个，提示你补进 cast.yml
- 全书抽三处：开篇 5 分钟、中段一章、结尾，重点听对话密集章有没有串音
