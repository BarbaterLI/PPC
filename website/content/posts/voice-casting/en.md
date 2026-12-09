---
title: "Casting Voices for Leads and Supporting Cast"
date: 2026-11-18
tags: [tutorial, voices]
excerpt: "A reusable workflow from character tiers to a finished cast.yml, wired to PPC's multi-voice casting."
---

A comfortable audiobook is seventy percent voice casting. Here is a reusable PPC-wired workflow: **profile → audition → bind → audit**.

## Step 1: tier the cast

Before touching anything, split the cast into tiers:

- **Leads (1–2)**: the most stage time; pick recognizable, fatigue-resistant voices
- **Key supporting (3–6)**: distinct personality lines; keep distance from the leads
- **Functional roles (the rest)**: fall through to the `default` voice

Don't know who appears? Run `ppc ai discover ./novel_chapters` — a local-only candidate recall (speech/action verb anchors) costing zero API calls.

## Step 2: audition

Audition every voice on the same dialogue excerpt (~200 characters with emotional range). `ppc voices` enumerates candidates; keep three columns:

| Voice | Fits | Notes |
| --- | --- | --- |
| zh-CN-XiaoxiaoNeural | narrator | best steady narration |
| zh-CN-YunxiNeural | lead candidate | bright; thin on long passages |
| zh-CN-YunyangNeural | lead | steadier; newsy, slow it down |

## Step 3: write cast.yml

```yaml
narrator: zh-CN-XiaoxiaoNeural
default:  zh-CN-YunxiNeural
roles:
  Yang Yan:
    voice: zh-CN-YunxiNeural
    rate: "+15%"        # offset: impatient
    pitch: "-20Hz"      # offset: lower it
  Jiang Li:
    voice: zh-CN-YunyangNeural
    volume: "-10%"      # softer inner monologue
aliases:
  Taibai Jinxing: Li Chang   # fed to the annotation model only
```

Note that `rate` / `pitch` / `volume` are **offsets from globals** — whole-book pace tweaks keep relative pacing intact. Too lazy to hand-write? `ppc ai assign` generates it and `--save-cast` persists it.

## Step 4: AI annotation + human review

The regex matcher misfires on "quote before attribution". Bring in `ppc ai annotate` (quote-level labeling; measured: 633 quotes in one call):

```bash
ppc ai annotate ./txt --cast cast.yml    # writes <chapter>.annotated.txt previews
```

Previews carry `[voice:role]` markers (density via `marker_policy: all | changes`). Review the consecutive-quote switches and monologue blocks. The trailing `other:*` summary lists the top 8 unmapped roles — add them to cast.yml; until then they share `default`.

## Step 5: synthesize and spot-check

```bash
ppc convert ./novel_chapters ./audio \
    --cast cast.yml --merge-cut --subtitles
```

Spot-check three places: **first 5 minutes, one dialogue-heavy mid-book chapter, the ending**. Voice bleed, pace drift, monotone emotion are the three usual suspects. Editing a role? Edit cast.yml and re-run — the annotation cache fingerprints "chapter text + cast table", so only edited chapters re-annotate.
