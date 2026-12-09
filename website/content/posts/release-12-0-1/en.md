---
title: "v12.0.1: Multi-voice Casting, Level Up"
date: 2026-11-20
tags: [release, casting]
excerpt: "Per-role pooling cuts requests by 83%, LLM assigns voices, and per-role rate/pitch/volume lands — 12.0.1 completes radio-drama mode."
---

**v12.0.1** (2026-11) is the first stable maintenance release of the 12.x line. Beyond the casting trio below: two full repo audits (46 fixes, 6 P0s), startup performance (`--version` 690ms faster, `TTSEngine()` construction 12.5s → 1.0s), and a clean `ruff check src`.

## One: per-role pooling (--merge-cut)

Previously one fragment = one request. Now **all fragments of a character pool together**, one TTS request per batch, cut back by subtitle timestamps and reordered by original index. Measured on 20 chapters / 591 segments / 4 voices:

| Mode | Requests | Saved |
| --- | --- | --- |
| No pooling | 591 | — |
| Pooling (default) | **98** | **83%** |
| max_pieces=16 | 66 | 89% |
| Adjacent (conservative) | 591 | 0% |

Deliberately conservative: no SSML, no cross-character merges (the server rejects multi-voice SSML); the 1300-char batch cap hugs the 4096-byte transport limit.

## Two: LLM voice assignment

```bash
ppc ai assign ./novel_chapters \
    --candidate-voices zh-CN-YunxiNeural,zh-CN-XiaoxiaoNeural \
    --save-cast cast.yml
```

Results persist for reuse, with `ppc ai discover` (local-only candidate recall) and `ppc ai annotate` (quote-level labeling: 633 quotes in one call). Failures warn and fall back to regex — **conversion never blocks**.

## Three: per-role rate/pitch/volume

cast.yml roles take `rate` / `pitch` / `volume` as **offsets from globals**: whole-book tweaks still apply, relative pacing preserved. The pooling key becomes `(voice, rate, pitch, volume)` — same voice with different prosody never merges.

## Also worth the upgrade

- **Subtitles** (`--subtitles`): `.srt` on the final timeline, 50ms overlaps auto-trimmed
- **Attribution stripping** (`--strip-attribution`): the narrator skips "Li Ming said:"
- **Pure-punctuation quotes** merge into neighbor turns: fixes whole-chapter NoAudioReceived failures
- Annotation cache invalidates on cast.yml changes — no silent voice downgrades

Drop-in upgrade: configs migrate automatically, `ppc convert` unchanged. Details in the [casting docs](/en/docs/voices).
