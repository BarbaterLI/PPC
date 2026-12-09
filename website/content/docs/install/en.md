---
title: "Install & Deployment"
order: 2
desc: "Dependencies, Nuitka standalone packaging, WebUI build, and the acceptance checklist."
---

## From source (recommended start)

```bash
git clone https://github.com/BarbaterLI/PPC.git
cd PPC
pip install -r requirements.txt
python ppc.py --help
```

Python ≥ 3.12; Windows / Linux / macOS.

Optional extras: `pip install "ppc-next[audio]"` — pydub audio backend. Since v12 same-structure MP3 merging takes the zero-decode fast route, it is no longer required.

## First run

A commented `config.yml` is auto-generated next to the executable. Three keys to start: `tts.voice`, `tts.concurrency`, `tts.preset`.

## Nuitka standalone packaging (Windows)

```powershell
pip install nuitka

# with WebUI, build the frontend first (order matters):
cd webui\WebUI-Vue\WinUI-Web-Library; npm ci; npm run build; cd ..\..
cd webui\WebUI-Vue; npm ci; npm run build; cd ..\..

# package:
.\scripts\build_exe.ps1 -DryRun      # preview commands
.\scripts\build_exe.ps1 -Clean       # build → compiled_output\ppc.dist\
.\scripts\build_exe.ps1 -OneFile     # single-file (slower start)
.\scripts\build_exe.ps1 -NoLto       # faster build
.\scripts\build_exe.ps1 -Minimal     # without balcon/blb2txt (saves 13MB)
.\scripts\build_exe.ps1 -Jobs 8
```

Version and timestamp come from `src/version.py` automatically. If PowerShell complains about unsigned scripts:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Never hand-write the nuitka command

Three dependencies static analysis cannot see — miss one and you get "compiles fine, crashes at runtime":

| Dependency | Missing causes |
| --- | --- |
| `--include-package-data=src` | loses `config_template.yml` (no config on first run) and `help_commands.json` (`--help` degraded) |
| `--include-package=ruamel.yaml` | YAML falls back to `yaml.dump` — **all config comments wiped** |
| `rich._unicode_data` | needed by rich 13.x only; the script auto-detects |

### Which directories must ship

| Directory | Size | Missing causes |
| --- | --- | --- |
| `webui/WebUI-Vue/dist` | ~1 MB | `/webui` 404s |
| `extensions/` | 230 KB | built-in extensions vanish (core edge-tts unaffected) |
| `balcon/` | 1.9 MB | balcon backend errors "balcon.exe not found" |
| `blb2txt/` | 11 MB | 34 e-book formats unavailable for `split` |

`-Minimal` skips the last two; point `PPC_BALCON` / `PPC_BLB2TXT` at your own engine copies. Note `*.ppcext.zip` is **not** packaged — directory and zip are the same content twice.

### Acceptance

```bash
cd compiled_output/ppc.dist
./ppc.exe --version
./ppc.exe doctor --no-network    # all 14 checks pass
```

Golden test: move `extensions/`, `balcon/`, `blb2txt/` away and re-run doctor — it should show "extensions: 0 found" with all 14 checks green, proving they are optional enhancements.

## CI releases

`.github/workflows/release-python.yml`: ubuntu-latest + Python 3.12 + Nuitka (LLVM/clang), smoke tests, packaging, **Sigstore (cosign keyless) signing**, Release creation. Push a tag to release.

## Common install issues

| Symptom | Fix |
| --- | --- |
| pip install fails | Python ≥ 3.12; try a mirror |
| no config.yml generated | bare nuitka build missing `--include-package-data=src` — rebuild with the official script |
| WebUI 404 | `webui/WebUI-Vue/dist` missing from dist — build frontend first |
| mass test ERRORs on Windows | EDR bulk-delete guard — use `scripts/run_tests.sh` (see [CLI reference](/en/docs/cli)) |
