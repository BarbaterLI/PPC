---
title: "Extension Dev (1): Your First Extension"
order: 6
desc: "Scaffold with ppc ext create: .ppcext package structure, manifest.yml fields, permissions, and CLI subcommand registration."
---

> All code samples come from the actual repo (`extensions/`, `src/extensions/`), verified against 12.0.1.

## Why extensions instead of forking

CLI subcommands, text/audio hooks, TTS backends and WebUI pages can all ship as `.ppcext` packages — no need to fork the host:

- **Host stability**: plugins consume host capability only via the public seam `src/cli/extension_api.py` (`console` / `ColorTokens` / `get_icon`); host refactors never break plugins
- **Safe by default**: static security scan before install + permission sandbox at runtime (restricted filesystem / network / socket)
- **Install in seconds**: `ppc ext install` / `ppc ext uninstall`, no manual file copying

Three extensions ship in-repo — all real-world templates:

| Extension | What it does |
| --- | --- |
| `fanqie` | Fanqie novel downloader integration (install / update / tui / server, ships a WebUI page) |
| `balcon` | Balcon speech engine integration (external exe + ffmpeg tools) |
| `blb2txt` | E-book text extraction, 34 formats |

## Scaffold in one command

```bash
ppc ext create my_extension
# Or choose an output dir:
ppc ext create my_extension -o ./my_projects
```

You get `my_extension.ppcext.zip`; unzipped it is exactly two files — also the minimal structure for hand-writing one:

```text
my_extension/
├── manifest.yml      # identity, type, permissions, entry
└── extension.py      # entry implementation (Extension + ToolIntegration)
```

The class name is auto-derived by camel-casing: `my_extension` → `MyExtensionExtension`.

## manifest.yml field by field

```yaml
name: my_extension            # required; format is validated
version: "1.0.0"              # required
description: My first extension
author: your_name
extension_type: tool_integration
entry: "extension.py"         # required; relative to package root
entry_point: "extension:MyExtensionExtension"   # module:Class
tags: [demo]
permissions: []               # declare only what you use; sandbox checks this
min_ppc_version: "12.0.1"     # minimum host version
package_type: python          # python | executable
```

Required fields (`name` / `version` / `entry`) and name format are validated at install time — errors fail loudly, never silently.

### extension_type: the 12 types

| Value | Purpose |
| --- | --- |
| `tool_integration` | tool integration (fanqie / balcon / blb2txt) |
| `tts_backend` | TTS backend, auto-registered into the `ppc.tts.v1` registry (see [part 2](/en/docs/ext-tts)) |
| `text_preprocessor` / `text_postprocessor` | text before/after hooks |
| `split_strategy` | custom chapter splitting strategy |
| `audio_converter` | audio conversion hook |
| `metadata_provider` | metadata provider |
| `load_balance_strategy` / `health_check_strategy` / `task_scheduling_strategy` | distributed strategies |
| `metrics_exporter` | metrics exporter |
| `executor` | executor |

### permissions: the 8 permissions

| Permission | Grants |
| --- | --- |
| `filesystem_read` / `filesystem_write` / `filesystem_delete` | file read / write / delete |
| `network` | network requests |
| `subprocess` | spawn subprocesses |
| `config_read` / `config_write` | read / write config |
| `exec` | executable-type execution |

fanqie's real declaration needs all five (it downloads exes, spawns TUI, deletes install dir):

```yaml
permissions:
  - network
  - subprocess
  - filesystem_read
  - filesystem_write
  - filesystem_delete
```

## The entry class

Core of the generated skeleton (simplified):

```python
from src.extensions.base import (
    Extension, ExtensionMetadata, ExtensionType, ToolIntegration,
)

class MyExtensionExtension(Extension, ToolIntegration):
    def __init__(self):
        metadata = ExtensionMetadata(
            name="my_extension",
            version="1.0.0",
            description="My first extension",
            extension_type=ExtensionType.TOOL_INTEGRATION,
            tags=["demo"],
            permissions=[],
        )
        super().__init__(metadata)

    async def initialize(self) -> None:
        await super().initialize()    # called on load

    async def cleanup(self) -> None:
        await super().cleanup()       # called on unload

    def is_available(self) -> bool:
        return True    # fanqie checks here whether the downloader is installed
```

Lifecycle contracts: `initialize()` / `cleanup()` run automatically on load/unload; `is_available()` is the liveness probe; the `ToolIntegration` mixin enables CLI subcommands.

### Registering CLI subcommands

fanqie's approach — build a `typer.Typer` app in `cli.py` and hand it out. After install, `ppc fanqie install` just works:

```python
# extensions/fanqie/cli.py (excerpt)
import typer

app = typer.Typer(help="Fanqie novel downloader")

@app.command("install")
def install():
    """Install/update the downloader."""
    ...
```

fanqie registers 7 subcommands (install / update / tui / server / status / config / uninstall) — copy `extensions/fanqie/cli.py` for the full pattern.

## Install, verify, uninstall

```bash
ppc ext install ./my_extension.ppcext.zip   # runs the static security scan
ppc ext list                                # list extensions
ppc ext info my_extension                   # details
ppc doctor                                  # "extensions" check shows how many were found
ppc ext uninstall my_extension              # remove
```

On success the package expands into the repo-root `extensions/` directory (installed state); the zip is just the distributable form — same content, two shapes.

## Next in the series

- [Extension Dev (2): a TTS backend](/en/docs/ext-tts) — the six-method `ppc.tts.v1` protocol
- [Extension Dev (3): sandbox, security & publishing](/en/docs/ext-ref) — scanner rules, dependency laws, `build_ext_zip.py`
