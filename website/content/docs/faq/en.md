---
title: "FAQ"
order: 9
desc: "Install, synthesis, extensions and performance — answers from real failure scenarios."
---

## Install & startup

### What's the first command after install?

`ppc doctor` — 14 isolated checks (Python / deps / edge-tts / pydub / ffmpeg / config / writable dirs / ppc.tts.v1 backends / extensions / network). Single failures are quarantined; exit code 1 on failure; `--no-network` for offline machines.

### No config.yml on first run?

Almost always a bare nuitka build missing `--include-package-data=src` (lost `config_template.yml`). Rebuild with `scripts/build_exe.ps1`.

### "Script is not digitally signed"

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Synthesis

### Whole chapter fails with NoAudioReceived

The text contains pure-punctuation quotes (`“…”`) with nothing pronounceable. v12.0.1 merges those into the neighbor turn automatically — upgrade first, then check for stale caches.

### How to resume?

```bash
ppc convert ./novel_chapters ./audio --resume
```

Segment cache + per-segment journal (`.cache/<stem>/journal.json`, O(1) hit check); changed text/config invalidates hashes automatically — no stale reuse. Works after process crashes too.

### Voices bleed / quotes misattributed

Run `ppc ai annotate` (quote-level, 633 quotes in 1 call), which falls back to regex on failure. Typical root causes: quote-before-attribution, consecutive speaker switches, pure monologue.

### One character's pace drifts?

Check cast.yml for same-voice roles with different rate/pitch — the pooling key is `(voice, rate, pitch, volume)`, so different prosody means separate requests (correct, just more of them).

### The narrator reads "Li Ming said:"

Add `--strip-attribution`; `mode: verb` also trims trailing speech verbs.

### Bad config values?

Loud errors with location — never silently ignored.

## Extensions

### doctor says "extensions: 0 found"

The `extensions/` directory didn't ship next to the executable. Core edge-tts conversion is unaffected; restore the directory or `ppc ext install` the zips.

### balcon backend errors "balcon.exe not found"

The `balcon/` directory (1.9 MB) is missing. Set `PPC_BALCON` to your own engine path.

### Extension won't install: scanner flags eval/exec

Red lines: `eval()` / `exec()` are CRITICAL — use `ast.literal_eval()` or refactor; replace `shell=True` with argument lists. See [Extension Dev (3)](/en/docs/ext-ref).

### WebUI /api returns 401

You set `PPC_API_TOKEN` — all `/api/*` needs `Authorization: Bearer <token>`.

## Performance & testing

### Will my machine keep up?

```bash
ppc bench            # cold start / merge / IO triplet
ppc bench --save     # persist and compare later
```

### Merging is slow?

Same-structure MP3 takes the zero-decode fast route (60 segments: 28.7s → 0.16s). Slowness usually means non-MP3 output walked the decode path — install `ppc-next[audio]` and check your backend's format.

### Mass test ERRORs on Windows (fine one-by-one)

EDR/sandboxes abort "delete 50 files in one round" with `SystemExit: 1`. Use `scripts/run_tests.sh`, which sets `CODEBUDDY_SAFE_DELETE_ENABLED=0` before the process starts. Only tmp dirs are deleted.

### Upgrading from 11.x — config changes?

None needed. `src/config/migration.py` migrates automatically and prints a summary; new keys take defaults.
