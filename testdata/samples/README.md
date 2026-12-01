# PPC 仓颉版测试样本语料

本目录是端到端转换测试用的样本语料，全部为原创或公有领域内容，可安全用于
`ppc split` / `ppc convert` 的冒烟与回归测试。

## 样本清单

| 文件 | 用途 | 覆盖点 |
|---|---|---|
| `poem-classic.txt` | 单文件短文本（公有领域古诗） | 最小可转路径、`--one` 模式 |
| `numbers-mixed.txt` | 数字/日期/单位/标点密集 | 数字归一化、标点停顿 |
| `dialog-scene.txt` | 对话密集场景 | 多角色归属语、merge-cut 合批 |
| `mixed-cn-en.txt` | 中英混排 | 双语韵律、UTF-8 边界 |
| `chaptered-mini.txt` | 6 章微型小说（标准"第N章"标记） | `split` 章节识别、批量 convert |
| `long-paragraph.txt` | 长段落无换行 | 分句器长段切分、段长约束 |

## 推荐用法

```bash
# 1) 章节分割（不加标题分割线，避免朗读"等于等于"）
ppc split testdata/samples/chaptered-mini.txt --no-add-title-separator \
    -o /tmp/samples/chapters

# 2) 批量转换（Yunxi 男声 + 60% 读速 + 字幕）
ppc convert /tmp/samples/chapters -o /tmp/samples/out \
    --voice zh-CN-YunxiNeural --rate +60% --subtitles

# 3) 单文件模式（短文本，输出与输入同目录）
ppc convert --one testdata/samples/poem-classic.txt \
    --voice zh-CN-YunxiNeural --rate +60%
```

## 验收要点

1. 章节文件首行只有章节名，无 `====` 分割线（`--no-add-title-separator`）；
2. MP3 可被播放器正常识别，时长与文本长度同量级（+60% 读速下明显短于常速）；
3. `--subtitles` 产出的 `.srt` 时间轴单调不减、无重叠；
4. 数字文本（"2026年11月30日"、"3.14"、"第5名"）朗读符合中文习惯；
5. 对话文本的说话人归属语按 `--strip-attribution` 可剥离。
