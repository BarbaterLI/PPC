---
title: "A Novel in 591 Segments, Only 98 Requests"
date: 2026-11-25
tags: [performance, casting]
excerpt: "The --merge-cut ledger: 591 → 98 requests, 83% saved; why the batch cap is 1300 chars."
---

Motivation: people keep asking how the `--merge-cut` numbers are computed. Here is the measured ledger for the first 20 chapters of one novel.

## The scene

- 20 chapters, **591 synthesis fragments**, 4 voices (narrator + 3 roles)
- Each speaker turn is a fragment; one character's lines naturally scatter across the text
- Edge TTS splits every request's payload into **4096-byte** chunks, each opening a WebSocket

## Without pooling

591 fragments = 591 requests — even 30-character lines pay a full request lifecycle.

## With per-role pooling

All fragments of a character pool together, batched, one request per batch:

| Config | Requests | Saved |
| --- | --- | --- |
| Default (1300 chars/batch) | **98** | **83%** |
| max_pieces=4 | 171 | 71% |
| max_pieces=16 | 66 | 89% |
| Theoretical floor ceil(bytes/4096) | 37 | — |

## Why 1300 chars

Not arbitrary: a request's hard ceiling is ≈4096 bytes (UTF-8 Chinese = 3 bytes/char); 1300 chars hugs it. The old `max_merge_chars=12000` blew past the limit, so the fragment count did the throttling — 50k chars / 1231 fragments took **158 requests** at 8-per-batch, but only **46** at 1300-chars-per-batch.

The merge predicate also counts connections: merge only when `ceil((a+b)/4096) < ceil(a/4096)+ceil(b/4096)` — a merge that saves no connection is skipped, keeping cache granularity.

## What cuts it back

After synthesis, fragments cut back by `SentenceBoundary` timestamps and reorder by original `_seg_XXX.mp3` index. Four safety nets: alignment drift (punctuation-stripped comparison, per-fragment fallback), leading silence, 50ms frame overlap, all-or-nothing batches.

Live-network measurement: 6 segments / 2 voices → **2 requests (67% saved)**, subtitle order matching the text line by line.

## Boundaries

- Pooling key is `(voice, rate, pitch, volume)` — different prosody never shares a batch
- No SSML, no cross-character merges (the server rejects multi-voice SSML)
- Segment cache / journal / resume semantics fully preserved

Try it: `ppc convert ./novel ./audio --cast cast.yml --merge-cut --subtitles`. Details in the [casting docs](/en/docs/voices).
