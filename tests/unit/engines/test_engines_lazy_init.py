"""引擎层包入口惰性导出的回归测试。

``src/engines/__init__.py`` / ``src/engines/edge_tts/__init__.py`` 旧实现
在包初始化时急切导入全部子模块（含 edge_tts 的 SSL 上下文创建与 TTS 管线），
导致任何 ``import src.engines.tts_protocol`` 都连带加载数秒。现改为 PEP 562
惰性导出：导入子模块不再触发重依赖，显式访问导出名仍保持原有行为。
"""

from __future__ import annotations

import subprocess
import sys


def _run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )


def test_importing_engines_submodule_does_not_load_heavy_runtime() -> None:
    proc = subprocess.run(
        [sys.executable, "-X", "importtime", "-c", "import src.engines.tts_protocol"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    imported = [
        line.split("|")[-1].strip()
        for line in proc.stderr.splitlines()
        if line.startswith("import time:")
    ]
    for heavy in (
        "src.engines.http_client",
        "src.engines.tts_engine",
        "src.engines.edge_tts",
        "src.engines.edge_tts.communicate",
        "src.engines.edge_tts.voices",
    ):
        assert heavy not in imported, heavy


def test_engines_lazy_exports_still_work() -> None:
    code = """
from src.engines import TTSEngine, TTSEngineConfig, ChapterEngine
from src.engines import http_client as hc
from src.engines.edge_tts import constants
from src.engines.edge_tts import Communicate
from src.engines.edge_tts import exceptions
assert TTSEngine.__name__ == "TTSEngine"
assert TTSEngineConfig.__name__ == "TTSEngineConfig"
assert ChapterEngine.__name__ == "ChapterEngine"
assert hc.EdgeTTSHttpClient.__name__ == "EdgeTTSHttpClient"
assert constants.VOICE_LIST
assert Communicate.__name__ == "Communicate"
assert exceptions.NoAudioReceived.__name__ == "NoAudioReceived"
print("ok")
"""
    proc = _run(code)
    assert proc.returncode == 0, proc.stderr[-800:]
    assert proc.stdout.strip().endswith("ok")


def test_edge_tts_ssl_context_is_created_lazily() -> None:
    code = """
import src.engines.edge_tts.communicate as comm
import src.engines.edge_tts.voices as voices
assert comm._SSL_CTX is None
assert voices._SSL_CTX is None
ctx1 = comm._get_ssl_ctx()
ctx2 = comm._get_ssl_ctx()
assert ctx1 is ctx2 is comm._SSL_CTX
ctx3 = voices._get_ssl_ctx()
assert ctx3 is voices._SSL_CTX
print("ok")
"""
    proc = _run(code)
    assert proc.returncode == 0, proc.stderr[-800:]
    assert proc.stdout.strip().endswith("ok")
