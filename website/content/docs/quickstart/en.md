---
title: "Quick Start"
order: 1
desc: "Ten minutes to your first audiobook: install, config.yml, and one ppc convert command."
---

## What PPC is

PPC_NEXT is a **batch TTS audiobook factory**: it turns large batches of `.txt` chapter files into high-quality MP3 audiobooks. Built-in Edge TTS cloud synthesis (UA/MUID rotation, circuit breaking, rate limiting, silent retry), chapter splitting, resumable runs, failure isolation, multi-node distributed execution, a plugin ecosystem and a Vue WebUI.

## Requirements

| Item | Requirement |
| --- | --- |
| Python | ≥ 3.12 (Windows / Linux / macOS) |
| TTS engine | none — Edge TTS is built in |
| Optional | `pip install "ppc-next[audio]"` (pydub; not required for same-structure MP3 merging since v12) |

## Three steps

### 1. Install

```bash
git clone https://github.com/BarbaterLI/PPC.git
cd PPC
pip install -r requirements.txt
# run from source: python ppc.py --help
```

### 2. Configure

Edit `config.yml` (auto-generated on first run, fully commented):

```yaml
tts:
  voice: zh-CN-YunxiNeural   # voice model
  concurrency: 8             # 1-64
  preset: balanced           # speed | balanced | quality | custom
```

### 3. Convert

```bash
# batch-convert every .txt in a directory:
ppc convert ./novel_chapters ./audio

# whole-book output (chapter timeline + metadata, <title>.book.mp3):
ppc convert ./novel_chapters ./audio --book --book-title "Night Ferry"

# single file:
ppc convert chapter1.txt --one

# resume after interruption:
ppc convert ./novel_chapters ./audio --resume
```

## Multi-voice casting (worth trying)

```bash
# LLM auto voice assignment (OpenAI-compatible endpoint):
ppc ai assign ./novel_chapters \
    --candidate-voices zh-CN-YunxiNeural,zh-CN-XiaoxiaoNeural --save-cast cast.yml

# synthesize with speaker-turn voices + per-role pooling + subtitles:
ppc convert ./novel_chapters ./audio \
    --cast cast.yml --merge-cut --subtitles
```

`--merge-cut` batches all lines of the same character into one request (measured: 591 segments, 4 voices → 98 requests, 83% saved), then cuts back by subtitle timestamps.

## Prefer a UI?

```bash
ppc webui    # http://127.0.0.1:5000 (Flask + Vue3, SSE live progress)
```

## Self-check after install

```bash
ppc doctor    # 14 checks; exit code 1 on failure
```

Everything green, including "extensions: 3 found".

## Next steps

- [Install & Deployment](/en/docs/install) — Nuitka packaging, WebUI build
- [Configuration](/en/docs/config) — the ten config sections
- [Multi-voice casting](/en/docs/voices) — cast.yml and AI annotation
- [Extension dev tutorial](/en/docs/extensions) — write your own plugins
