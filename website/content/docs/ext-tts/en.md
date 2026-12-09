---
title: "Extension Dev (2): Writing a TTS Backend"
order: 7
desc: "The ppc.tts.v1 protocol: wrap any OpenAI-compatible or private TTS service with auto-registration and doctor probing."
---

> Protocol lives in `src/engines/tts_protocol.py`; the built-in reference implementation is `src/engines/backends/openai_http.py`.

## What ppc.tts.v1 is

PPC abstracts "synthesize text into audio" as the backend protocol `ppc.tts.v1` (`PROTOCOL = "ppc.tts.v1"`), managed by a lazy `backend_registry`. The built-in `openai_http` backend talks to any `POST {base_url}/audio/speech` endpoint (OpenAI, Kokoro-FastAPI, GPT-SoVITS-v2pro, F5-TTS-Server, docker-llama-tts…). Wrapping your own service is one class.

The protocol is **duck-typed**: no base class to inherit — implement the agreed methods and `negotiate()` accepts you. This keeps the engines layer independent from the extension framework.

## The protocol surface

| Method | Purpose | Note |
| --- | --- | --- |
| `get_name() -> str` | backend name (registry key) | e.g. `"openai_http"` |
| `protocol_version() -> str` | returns `"ppc.tts.v1"` | for negotiation |
| `capabilities() -> BackendCapabilities` | capability flags | `voices=True` enables `ppc voices`; `probe=True` enables doctor |
| `is_available() -> bool` | static availability | no network calls |
| `async probe() -> tuple[bool, str]` | health probe | called by `ppc doctor` |
| `async list_voices() -> list[dict]` | enumerate voices | best-effort, empty is fine |
| `async synthesize(...) -> Any` | synthesize | the core, see signature below |

Full `synthesize` signature (as in `openai_http`):

```python
async def synthesize(
    self,
    text: str,
    voice: str,
    *,
    rate: str = "+0%",        # e.g. "+40%"
    volume: str = "+0%",
    pitch: str = "+0Hz",
    output_path: Path | str | None = None,   # where audio lands
    **kwargs,
) -> Any:
```

`voice` is whatever `tts.voice` in `config.yml` holds; convert `rate` to your service's semantics (openai_http maps `"+40%"` → `speed=1.4`, clamped 0.25–4.0).

## A complete minimal backend

~80 lines to wrap an OpenAI-compatible service:

```python
from pathlib import Path
from typing import Any

import httpx

from src.engines.tts_protocol import PROTOCOL, BackendCapabilities


class MyBackend:
    """OpenAI-compatible backend (duck-typed ppc.tts.v1)."""

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        opts = options or {}
        self.base_url = opts.get("base_url", "http://127.0.0.1:8000/v1").rstrip("/")
        self.api_key = opts.get("api_key", "")
        self.model = opts.get("model", "tts-1")
        self.timeout = float(opts.get("timeout", 120))

    # ---- protocol surface ----
    def get_name(self) -> str:
        return "my_backend"

    def protocol_version(self) -> str:
        return PROTOCOL

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(voices=True, probe=True)

    def is_available(self) -> bool:
        return self.base_url.startswith(("http://", "https://"))

    async def probe(self) -> tuple[bool, str]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                r = await client.get(
                    f"{self.base_url}/models",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                return r.status_code == 200, f"HTTP {r.status_code}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    async def list_voices(self) -> list[dict[str, Any]]:
        return []    # endpoint has no voice enumeration? empty is fine

    async def synthesize(self, text, voice, *, rate="+0%", volume="+0%",
                         pitch="+0Hz", output_path=None, **kwargs) -> Any:
        payload = {"model": self.model, "input": text, "voice": voice,
                   "response_format": "mp3"}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.post(
                f"{self.base_url}/audio/speech", json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            r.raise_for_status()
        from src.utils.files import atomic_write_bytes
        path = Path(output_path)
        atomic_write_bytes(path, r.content)
        return path
```

## Registration & usage

### Option A: package as a `tts_backend` extension (for distribution)

Set `extension_type: tts_backend` in `manifest.yml`. The loader **auto-registers** `TTS_BACKEND`-type extensions into the registry (`source="extensions"`) and auto-unregisters on unload — you write zero registration code. Manifest basics are in [part 1](/en/docs/extensions); just change the type.

### Option B: enable via config

```yaml
tts:
  backend_plugin: "my_backend"    # empty = built-in edge_tts
```

`openai_http` reads env vars: `PPC_TTS_OPENAI_HTTP_BASE_URL` / `_API_KEY` / `_MODEL` / `_TIMEOUT` (constructor options take precedence).

### Verify

```bash
ppc doctor        # the "ppc.tts.v1 backends" check calls probe()
ppc voices        # routed by capabilities().voices
```

## Three protocol disciplines

1. **Classify your errors**: raise `NetworkError` (retry), `TransientError` (backoff), `PermanentError` (quarantine) from `src.core.exceptions` — the host's circuit breaker / exponential backoff / failure isolation depends on it.
2. **One-way dependencies**: the protocol is owned by `src/engines`; backends duck-type it and never import `src.extensions`.
3. **MP3 passthrough is optimal**: MP3 bytes flow straight into the zero-decode merge pipeline (same-structure MP3 fast route: 60 segments 28.7s → 0.16s). Other formats still work, but merging decodes.

## Next

[Extension Dev (3): sandbox, security & publishing](/en/docs/ext-ref) — scanner allow-lists, `SecurityLevel`, single-source packaging with `build_ext_zip.py`.
