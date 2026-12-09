---
title: "CLI Command Reference"
order: 5
desc: "All 13 command groups: convert / split / ai / ext / dist / doctor / bench… common flags and combos."
---

> Full flags live behind `ppc <command> --help`; `ppc help` opens an interactive help browser.

## Command groups

| Command | Purpose | Typical use |
| --- | --- | --- |
| `ppc convert` | batch conversion (core) | txt → MP3 audiobooks |
| `ppc split` | chapter splitting | long files, e-book extraction |
| `ppc batch` | batch archiving | organize chapter dirs |
| `ppc resume` | resume | fill gaps after interruption |
| `ppc voices` | voice enumeration | pick voices |
| `ppc config` | config inspect/edit | read/write config.yml |
| `ppc ai` | AI assistance | voice assignment, quote-level annotation |
| `ppc ext` | extension management | install/list/uninstall |
| `ppc dist` | distributed | master / node |
| `ppc webui` | web interface | Flask + Vue3 with SSE progress |
| `ppc help` | help browser | interactive docs |
| `ppc bench` | performance baseline | cold start / merge / IO triplet |
| `ppc doctor` | diagnostics | 14 isolated checks |

## convert: common flags

```bash
ppc convert <input_dir> <output_dir> [flags]

--one               # single file: ppc convert chapter1.txt --one
--resume            # resume (segment cache + journal crash recovery)
--book              # whole-book output: <title>.book.mp3 (ID3v2.4 CTOC/CHAP)
--book-title "Name"
--cast cast.yml     # multi-voice casting (speaker-turn level)
--merge-cut         # per-role pooling + subtitle-timestamp cut-back
--subtitles         # emit .srt
--preset speed|balanced|quality|custom
--rate / --volume / --pitch    # global prosody (cast values are offsets)
```

## ai: the LLM quartet

```bash
ppc ai assign ./novel_chapters \
    --candidate-voices zh-CN-YunxiNeural,zh-CN-XiaoxiaoNeural \
    --save-cast cast.yml       # auto voice assignment, saved for reuse
ppc ai annotate ./txt --cast cast.yml        # quote-level annotation (+preview)
ppc ai annotate ./txt --cast cast.yml --no-preview
ppc ai discover ./novel_chapters             # local-only candidate roles
ppc ai doctor                               # offline dependency/key check
```

Annotation is cached per chapter — reruns cost zero LLM calls; on failure it warns and falls back to the regex matcher per chapter, never blocking conversion.

## doctor & bench

```bash
ppc doctor              # 14 checks: Python/deps/edge-tts/pydub/ffmpeg/config/
                        # writable dirs/ppc.tts.v1 backends/extensions/network
ppc doctor --no-network # offline
ppc doctor --json       # structured output; exit code 1 on failure

ppc bench               # cold start / audio merge / IO passes
ppc bench --save        # persist for before/after comparison
```

## dist: distributed

master / node with health checks, load balancing and task migration:

```bash
ppc dist node  --host 0.0.0.0 --port 8300 --max-concurrency 8
ppc dist master
```

## Environment variables

| Variable | Effect |
| --- | --- |
| `PPC_API_TOKEN` / `--api-token` | Bearer auth for WebUI `/api/*` |
| `PPC_TTS_OPENAI_HTTP_BASE_URL` | openai_http base (default `http://127.0.0.1:8000/v1`) |
| `PPC_TTS_OPENAI_HTTP_API_KEY` | openai_http key |
| `PPC_TTS_OPENAI_HTTP_MODEL` | model (default `tts-1`) |
| `PPC_TTS_OPENAI_HTTP_TIMEOUT` | timeout seconds (default 120) |
| `PPC_BALCON` / `PPC_BLB2TXT` | custom engine paths (minimal builds) |

## Development & testing

```bash
scripts/run_tests.sh               # full offline suite (180 test files)
scripts/run_tests.sh tests/smoke   # CLI smoke
python -m ruff check src           # lint (0-error baseline)
python -m mypy src                 # types
python scripts/clean_caches.py --yes
```

Why `scripts/run_tests.sh` instead of raw pytest: some EDR/sandbox environments treat "delete 50 files in one round" as a bulk delete and abort with `SystemExit: 1`. The script sets `CODEBUDDY_SAFE_DELETE_ENABLED=0` **before** the process starts. Only tmp dirs are deleted — real data is untouched.
