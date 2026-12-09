---
title: "v12.0.0: Five Features, Three Speedups"
date: 2026-09-15
tags: [release, architecture]
excerpt: "Whole-book output, cast.yml multi-voice, the ppc.tts.v1 protocol, ppc doctor, segment journal crash recovery — and the 180x merge."
---

**v12.0.0** (2026-09) is a watershed: three deep performance tracks + five capabilities + dependency pruning. The 12.x "radio drama mode" starts here.

## Five new capabilities

1. **`ppc convert --book`**: whole-book zero-decode assembly into a single file, ID3v2.4 CTOC + CHAP chapter timeline (ffprobe / mpv / MusicBee readable, chapter-skippable), producing `<title>.book.mp3`
2. **Multi-voice `cast.yml`**: speaker-turn-level voice switching across 5 quote delimiters, forward tags, backward attribution, dashes and pronoun inheritance
3. **`ppc.tts.v1` protocol**: version negotiation + capability flags + lazy registry; the built-in `openai_http` backend plugs into Kokoro / GPT-SoVITS / F5-TTS; extension backends auto-register
4. **`ppc doctor`**: 14 isolated checks, failures quarantined, exit code 1
5. **Segment journal crash recovery**: `.cache/<stem>/journal.json` per-segment records, O(1) hit checks, automatic invalidation on text/config change

## Three speedups

| Metric | Before | After |
| --- | --- | --- |
| Cold-start imports | 380 modules | **222 (−41%)** |
| 60-segment MP3 merge | 28.7s (pydub) | **0.16s (≈180×)** |
| Reads per file | 2 | **1** (encoding probe reads 0 full files) |

The merge speedup is raw-byte MP3 frame probing + zero-decode frame concatenation — same-structure MP3 never decodes again. Side effect: `pydub` / `audioop-lts` moved from required to optional extras `audio`.

## Pruning

Dead modules with zero consumers removed (`src/tracing/`, 823 lines; `src/scheduler/`, 359 lines; …) along with never-imported deps (`croniter`, `markdown`); `scripts/find_dead_modules.py` guards against revival. The stale root `fanqie/` copy is gone — `extensions/fanqie/` is the single source of truth.

Upgrading from 11.x: automatic config migration; new keys `tts.backend_plugin` and `tts.cast_file` default sanely.

> Full history in [CHANGELOG.md](https://github.com/BarbaterLI/PPC/blob/main/CHANGELOG.md).
