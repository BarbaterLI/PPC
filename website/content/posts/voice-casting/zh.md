---
title: "如何给主角和配角挑音色：角色分配实践"
date: 2026-11-18
tags: [教程, 音色]
excerpt: "从人设分层到 cast.yml 落盘，一套配好 PPC 多角色配音的可复用工作流。"
---

一本听感舒服的有声书，七分靠音色分配。本文给出一套配好 PPC 的可复用流程：**先立人设 → 再试音 → 后绑定 → 全书校对**。

## 第一步：给角色分层

动手前先把出场角色分成三档：

- **主角（1–2 人）**：全书戏份最重，优先用辨识度高、耐听的音色
- **重要配角（3–6 人）**：有独立性格线，音色要和主角拉开距离
- **功能性角色（其余）**：落到 `default` 音色即可

不知道出场角色有谁？跑一遍 `ppc ai discover ./novel_chapters`——纯本地召回候选名单（言说/动作动词锚点），不花一分钱 API 费。

## 第二步：小样试听

用同一段对话文本（建议 200 字、含情绪起伏）逐个试音色。`ppc voices` 枚举候选，试听记录三列：

| 音色 | 匹配角色 | 备注 |
| --- | --- | --- |
| zh-CN-XiaoxiaoNeural | 旁白 | 平稳叙事最佳 |
| zh-CN-YunxiNeural | 男主候选 | 明亮，长段落略薄 |
| zh-CN-YunyangNeural | 男主 | 更稳，新闻感需压速 |

## 第三步：写进 cast.yml

```yaml
narrator: zh-CN-XiaoxiaoNeural
default:  zh-CN-YunxiNeural
roles:
  杨砚:
    voice: zh-CN-YunxiNeural
    rate: "+15%"        # 语速偏移：急性子
    pitch: "-20Hz"      # 音调偏移：压一点
  姜礼:
    voice: zh-CN-YunyangNeural
    volume: "-10%"      # 内心独白轻一点
aliases:
  太白金星: 李长         # 只喂给标注模型归一，不改正文
```

注意 `rate` / `pitch` / `volume` 配的是**相对全局的偏移**：全局调快 10% 时角色相对快慢不丢。懒得手写？`ppc ai assign` 一条命令生成，`--save-cast` 落盘复用。

## 第四步：AI 标注 + 人工校对

正则匹配器遇到「引号在前、归属在后」容易串音，上 `ppc ai annotate`（引号级判定，实测 20 章 633 个引号只要 1 次调用）：

```bash
ppc ai annotate ./txt --cast cast.yml    # 出 <章节>.annotated.txt 预览
```

预览文件里 `[voice:角色名]` 标记密度可控（`marker_policy: all | changes`）。人工重点看：连续引号换人处、整段内心独白处。结束时的 `其他:*` 汇总会列出前 8 个没进表的角色——补进 cast.yml 就行，它们之前统一落在 `default`。

## 第五步：合成与全书抽查

```bash
ppc convert ./novel_chapters ./audio \
    --cast cast.yml --merge-cut --subtitles
```

合成完抽听三处：**开篇 5 分钟、中段一章（挑对话密集的）、结尾**。重点确认音色没串位、语速稳定、情绪段落没念成流水账。要改某个角色？改 cast.yml 重跑——标注缓存按「章节正文 + 角色表」指纹失效，改过的章节自动重标，没改的零成本复用。
