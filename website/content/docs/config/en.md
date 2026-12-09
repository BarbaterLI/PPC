---
title: "Configuration"
order: 3
desc: "The ten sections of config.yml: tts synthesis keys, presets, timeout modes and WebUI auth."
---

> `config.yml` is auto-generated with comments; comments survive write-backs (ruamel round-trip). This page covers the high-frequency keys only.

## Ten top-level sections

```yaml
core:           # core paths & behavior
tts:            # synthesis (this page)
split:          # chapter splitting rules
batch:          # batch archiving
performance:    # worker pool / IO
network:        # network & proxy
reliability:    # circuit breaker / retries / quarantine
distributed:    # master/node
fanqie:         # fanqie extension config
extensions:     # extension behavior (sandbox level…)
output:         # output format
```

## tts: high-frequency keys

```yaml
tts:
  preset: balanced          # speed | balanced | quality | custom
  voice: zh-CN-YunxiNeural
  concurrency: 8            # 1-64
  retries: 3
  rate: +0%                 # global rate (cast.yml values are offsets)
  pitch: +0Hz               # global pitch
  max_segment_length: 2500
  min_segment_length: 100
  segment_silence_ms: 100
  segment_bitrate: 48k      # matches Edge TTS source
  rate_limit: 100           # requests per second
  backend_plugin: ""        # ppc.tts.v1 backend; empty = built-in edge_tts
  cast_file: ""             # multi-voice casting table
  merge_cut: ...            # per-role pooling
  llm_assign: ...           # LLM voice assignment
  annotate: ...             # quote-level annotation
```

## Timeout modes

```yaml
tts:
  timeout: 120          # seconds; 0 = auto-derived
  timeout_mode: auto    # fixed | auto | adaptive | synthetic
```

| Mode | Logic |
| --- | --- |
| `fixed` | constant |
| `auto` | derived from history (default) |
| `adaptive` | P95/average weighting + text complexity |
| `synthetic` | fixed baseline + adaptive history + heuristics (timeout grows 1.25×, shrink at 0.8× P90) |

## Presets

`--preset speed|balanced|quality|custom` mirrors `tts.preset` — four combinations of concurrency / segmentation / retries.

## Migration

`src/config/migration.py` migrates old configs automatically on major upgrades (e.g. 11 → 12 strips removed sections `features`/`webhook`/`rate_limit`, stamps `_migrated_from`) and prints a summary. New keys take defaults — old configs upgrade seamlessly.

## WebUI auth

```bash
export PPC_API_TOKEN=your-token   # or ppc webui --api-token
```

All WebUI `/api/*` endpoints then require `Authorization: Bearer <token>`.

## Where per-role settings live

Voice / rate / pitch / volume / aliases per role go in a separate `cast.yml`, not the main config — see [Multi-voice casting](/en/docs/voices). Remember: cast rate/pitch/volume are **offsets** — `tts.rate: +10%` plus a role `+15%` yields `+25%`.

## Validation

Config errors fail loudly with the location: `rate: 快` (bad value), `speed:` (misspelled key), a role missing `voice` — all rejected, never silently ignored.
