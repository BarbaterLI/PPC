---
title: "Multi-voice Casting"
order: 4
desc: "cast.yml syntax, per-role prosody offsets, LLM voice assignment and quote-level annotation in practice."
---

## Minimal cast.yml

```yaml
narrator: zh-CN-XiaoxiaoNeural   # narrator
default: zh-CN-YunxiNeural       # fallback for unmapped roles
roles:
  Feng Xiaoxiao:
    voice: zh-CN-XiaoyiNeural    # shorthand: voice only
```

Usage: `ppc convert ./novel_chapters ./audio --cast cast.yml` (or set `tts.cast_file`).

Recognition is **speaker-turn level**: 5 quote delimiters (`“”「」『』""''`), forward tags (`Li Ming:`), backward attribution (`”, Li Ming laughed`), dashes (`——Li Ming:`), pronoun inheritance, consecutive-quote inheritance; longest-match with CJK negative lookbehind (`Xiao Li` never matches `Li`).

## Per-role prosody: offset semantics

```yaml
roles:
  Yang Yan:
    voice: zh-CN-YunxiNeural
    rate: "+15%"      # global +10% → final +25%
    pitch: "-20Hz"    # global +0Hz → final -20Hz
  Jiang Li:
    voice: zh-CN-YunyangNeural
    volume: "-10%"    # softer inner monologue
```

Three rules:

1. Values are **offsets relative to globals**: final = `tts.rate` + role offset, clamped to ±100% / ±100Hz. Global tweaks stay effective while relative pacing is preserved.
2. **Same voice with different prosody never merges into one batch** — the pooling key is `(voice, rate, pitch, volume)`.
3. Strict validation: `rate: fast`, misspelled keys, missing `voice` all error with location.

`aliases` only normalizes names for the annotation model — **the text itself is never modified**.

## LLM auto voice assignment

```bash
ppc ai discover ./novel_chapters           # local-only candidate roles
ppc ai assign ./novel_chapters \
    --candidate-voices zh-CN-YunxiNeural,zh-CN-XiaoxiaoNeural \
    --save-cast cast.yml
```

`--save-cast` targeting an existing file requires `--force` — hand-written cast.yml files are never silently overwritten.

## Quote-level annotation

The regex matcher guesses speakers by "name + colon" and misfires on "quote before attribution", "consecutive quotes switching speakers", or pure inner monologue. `ppc ai annotate` labels every quote — **measured: 20 chapters, 633 quotes, a single call**:

```bash
ppc ai annotate ./txt --cast cast.yml              # annotate + preview
ppc ai annotate ./txt --cast cast.yml --no-preview # warm cache only

ppc convert ./txt ./out --cast cast.yml --merge-cut --subtitles \
    --strip-attribution --keep-segment-cache
```

Key facts:

- The model outputs run-lengths `[[start,end,"role"],…]`, never the text itself (verifiable seamless coverage)
- Chapters merge into one request (300k chars in / 60k out), auto-splitting beyond; a bad batch retries per chapter
- The **cache key fingerprints role names + aliases** — edit cast.yml and stale annotations invalidate automatically
- Failures (no key / network / bad JSON) only warn and fall back to the regex matcher per chapter
- `--strip-attribution` removes "Li Ming said:" attributions; `mode: verb` also trims trailing speech verbs
- Pure-punctuation quotes (`“…”`) merge into the neighbor turn — otherwise Edge TTS returns NoAudioReceived

## Per-role pooling (--merge-cut)

All fragments of a character pool into batches of one TTS request each; after synthesis, pieces cut back by SentenceBoundary timestamps and reorder by original index. Measured on 20 chapters: 591 segments, 4 voices → **98 requests (83% saved)**. Batch size is a hard configurable cap (`max_merge_chars` 1300 ≈ the 4096-byte transport limit).

Four safety nets: alignment drift falls back to per-fragment; leading silence cut from 0; 50ms overlap resolved to the next fragment's start; all-or-nothing batches. **No SSML, no cross-character merging** (the server rejects multi-voice SSML).

## Auditing

- Run `ppc ai annotate --no-preview` and watch the `other:*` summary — the top 8 unmapped roles tell you what to add to cast.yml
- Spot-check three places: first 5 minutes, one mid-book chapter, the ending — dialogue-heavy chapters for voice bleed
