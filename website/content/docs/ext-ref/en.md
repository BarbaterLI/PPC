---
title: "Extension Dev (3): Sandbox, Security & Publishing"
order: 8
desc: "Static scan rules, the three-tier sandbox, host seam and dependency laws, plus build_ext_zip.py single-source packaging."
---

> Source of truth: `src/extensions/scanner.py`, `src/extensions/sandbox.py`, `src/cli/extension_api.py`, `scripts/build_ext_zip.py`.

## The three-layer security model

| Layer | When | What |
| --- | --- | --- |
| Static security scan | at install (`ppc ext install`) | scans code for high-risk calls; rejects or warns |
| Permission sandbox | at runtime | restricted filesystem / network / socket |
| IPC isolation | process-level | named pipes / sockets; a crash never takes down the host |

### Static scan rules (excerpt)

The scanner keeps a pattern → severity table:

| Hit | Severity | Fix |
| --- | --- | --- |
| `eval(` | CRITICAL | use `ast.literal_eval()` |
| `exec(` | CRITICAL | refactor away dynamic execution |
| `pickle` | high | no matching permission and inherently risky |
| `ctypes` | high | same |
| `subprocess` + `shell=True` | high | use argument lists |

Rule of thumb: **high-risk calls without a matching permission never pass**; `shell=True` is flagged even with subprocess permission. The report includes fix suggestions.

### Sandbox levels

The `extensions` section of `config.yml` controls what happens to un-permitted operations:

| Level | Behavior |
| --- | --- |
| `strict` | raise (recommended) |
| `warn` | warn and allow |
| `allow` | allow silently (debugging only) |

`allowed_hosts` narrows network to a domain allow-list; `resource_limits` caps CPU/memory budgets.

## The host seam: what you may import

The **only** sanctioned entry point is `src/cli/extension_api.py`:

```python
from src.cli.extension_api import console, ColorTokens, get_icon
```

- `console` — rich console output
- `ColorTokens` — official color tokens (same source as host UI)
- `get_icon` — icons

**Never import host internals** like `src.cli.design.tokens` or `src.cli.output.console`. If a plugin imports internals, one host refactor breaks every plugin; the seam is the compatibility contract.

## Dependency laws

```text
engines ──one-way──> extensions protocol layer (ppc.tts.v1 is owned by engines)
extensions ──one-way──> engines (loader registers/unregisters backends)
cli talks to src.cli.output directly; extensions go through extension_api
```

Your extension may import `src.extensions.base`, `src.engines.tts_protocol`, `src.cli.extension_api` — and must never make the host depend on you.

## Packaging & publishing

### Single-source rule

The `extensions/<name>/` directory is the **single source of truth**; the `.ppcext.zip` is rebuilt from it:

```bash
python scripts/build_ext_zip.py      # rebuilds <name>.ppcext.zip
```

A guard test enforces this — **never hand-edit the zip**. Edit the directory, run the script.

### What a package may contain

fanqie as reference:

```text
extensions/fanqie/
├── manifest.yml               # manifest
├── extension.py               # entry class
├── cli.py                     # CLI subcommand group (7 commands)
├── downloader_core.py         # business modules
├── downloader_parser.py
├── downloader_network.py
├── webui/index.html           # optional WebUI page
└── .installed                 # host-generated marker (don't create it)
```

`requirements` declares pip deps; a `webui/` directory shows up in the WebUI extensions page.

### executable extensions

With `package_type: executable` validation is stricter: `sha256` is mandatory (64 hex chars, integrity check) and `entry_point` is required. Suits closed-source distribution — the extension talks to the host over IPC (named pipes / sockets) and `process_manager.py` manages its lifecycle.

## Pre-publish checklist

- [ ] `ppc ext create` skeleton runs and shows up in `ppc ext list`
- [ ] manifest `permissions` declares only what you actually use
- [ ] zip rebuilt via `python scripts/build_ext_zip.py`, not hand-packed
- [ ] `ppc doctor` "extensions" check looks right
- [ ] no `eval` / `exec` / `pickle` / `shell=True` in code
- [ ] only the public seam imported; no host internals
- [ ] `min_ppc_version` reflects a version you actually tested

## Series recap

- [Part 1: your first extension](/en/docs/extensions) — scaffold, manifest, CLI subcommands
- [Part 2: TTS backend](/en/docs/ext-tts) — the ppc.tts.v1 protocol
- Built something? Open a PR to add your extension link to the README, or show it off in [GitHub Issues](https://github.com/BarbaterLI/PPC/issues)
