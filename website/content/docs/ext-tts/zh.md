---
title: "扩展开发（二）：写一个 TTS 后端"
order: 7
desc: "ppc.tts.v1 协议六件套详解：对接任意 OpenAI 兼容或私有 TTS 服务，自动注册、doctor 探活。"
---

> 协议定义在 `src/engines/tts_protocol.py`，内置参考实现 `src/engines/backends/openai_http.py`（全文可读）。

## ppc.tts.v1 是什么

PPC 把「合成一段文字为音频」抽象成一个后端协议 `ppc.tts.v1`：协议常量 `PROTOCOL = "ppc.tts.v1"`，由惰性注册表 `backend_registry` 管理。内置后端 `openai_http` 能对接任意暴露 `POST {base_url}/audio/speech` 的服务（OpenAI、Kokoro-FastAPI、GPT-SoVITS-v2pro、F5-TTS-Server、docker-llama-tts…），而你要接入的私有服务，写一个类就够了。

协议是**鸭子类型**协商：不继承任何基类，实现约定方法即被视为后端（`negotiate()` 负责版本协商）。这一设计让 engines 层不必依赖扩展框架。

## 协议六件套

| 方法 | 作用 | 备注 |
| --- | --- | --- |
| `get_name() -> str` | 后端名（注册键） | 如 `"openai_http"` |
| `protocol_version() -> str` | 返回 `"ppc.tts.v1"` | 协商用 |
| `capabilities() -> BackendCapabilities` | 能力声明 | `voices=True` 才会被 `ppc voices` 枚举；`probe=True` 支持 doctor 探活 |
| `is_available() -> bool` | 静态可用判断 | 不发网络请求 |
| `async probe() -> tuple[bool, str]` | 健康探测 | `ppc doctor` 调用，返回 (是否健康, 描述) |
| `async list_voices() -> list[dict]` | 枚举语音 | 尽力而为，端点没有就返回空 |
| `async synthesize(...) -> Any` | 合成 | 核心方法，签名见下 |

`synthesize` 的完整签名（以 `openai_http` 为准）：

```python
async def synthesize(
    self,
    text: str,
    voice: str,
    *,
    rate: str = "+0%",        # 语速，如 "+40%"
    volume: str = "+0%",
    pitch: str = "+0Hz",
    output_path: Path | str | None = None,   # 音频落盘路径
    **kwargs,
) -> Any:
```

`voice` 就是 `config.yml` 里 `tts.voice` 配的值；`rate` 需要转成你自己服务的语速语义（openai_http 里 `"+40%"` → `speed=1.4`，夹在 0.25–4.0）。

## 完整最小实现

一百行以内接一个 OpenAI 兼容服务（骨架，可直接改成你的）：

```python
from pathlib import Path
from typing import Any

import httpx

from src.engines.tts_protocol import PROTOCOL, BackendCapabilities


class MyBackend:
    """我的 OpenAI 兼容后端（ppc.tts.v1 鸭子类型实现）"""

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        opts = options or {}
        self.base_url = opts.get("base_url", "http://127.0.0.1:8000/v1").rstrip("/")
        self.api_key = opts.get("api_key", "")
        self.model = opts.get("model", "tts-1")
        self.timeout = float(opts.get("timeout", 120))

    # ---- 协议面 ----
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
        return []    # 端点不提供语音枚举就返回空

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
        # 写盘用原子写，宿主侧保证 .part 语义
        from src.utils.files import atomic_write_bytes
        path = Path(output_path)
        atomic_write_bytes(path, r.content)
        return path
```

## 注册与使用

### 方式一：打包成 `tts_backend` 扩展（推荐分发用）

`manifest.yml` 里写 `extension_type: tts_backend`，加载器发现 `TTS_BACKEND` 型扩展会**自动注册**进后端注册表（`source="extensions"`），卸载时自动反注册（`unregister_source("extensions")`）——你不用写任何注册代码。教程见[第一篇](/docs/extensions)的 manifest 写法，把类型换掉即可。

### 方式二：配置启用

`config.yml`：

```yaml
tts:
  backend_plugin: "my_backend"    # 空 = 内置 edge_tts 默认路径
```

`openai_http` 的配置走环境变量：`PPC_TTS_OPENAI_HTTP_BASE_URL` / `_API_KEY` / `_MODEL` / `_TIMEOUT`（构造参数优先于环境变量）。

### 验证

```bash
ppc doctor        # 「ppc.tts.v1 后端」检查项会调用 probe()
ppc voices        # 按 capabilities().voices 路由枚举
```

## 三条协议纪律

1. **错误要分类**：抛 `NetworkError`（可重试）、`TransientError`（退避重试）、`PermanentError`（进隔离区不再重试），宿主的熔断 / 指数退避 / 失败隔离才正确工作。类在 `src.core.exceptions`。
2. **engines 与 extensions 单向依赖**：协议归 `src/engines` 所有；扩展侧访问注册表用延迟导入，内置后端按鸭子类型实现、不继承扩展基类。你的后端同样不要 import `src.extensions`。
3. **MP3 直通最优**：返回 MP3 字节流可直通宿主的零解码合并管线（同构 MP3 快路由，60 段 28.7s → 0.16s）；非 MP3 输出也可以工作，但合并会走解码路径。

## 下一篇

[扩展开发（三）：沙箱、安全与发布](/docs/ext-ref)——安全扫描禁令清单、`SecurityLevel` 三档、`build_ext_zip.py` 单源打包。
