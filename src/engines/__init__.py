"""引擎层 - 核心处理引擎

提供 TTS、分章、EPUB 等核心处理能力。

实现为**惰性导出**（PEP 562）：模块级 ``__getattr__`` 只在首次访问某个
导出名时才导入其所在子模块。旧实现包初始化即导入 ``http_client`` /
``tts_engine``，导致任何 ``from src.engines.<submodule> import ...``（如
扩展加载器注册 TTS 后端时导入 ``src.engines.tts_protocol``）都会连带加载
``src.engines.edge_tts``（含 module 级 SSL 上下文创建）与整套 TTS 管线，
``ppc ext --help`` 冷启动因此多花 ~7–9 s。
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "TTSEngine",
    "TTSEngineConfig",
    "ChapterEngine",
    "ChapterInfo",
    "EPUBEngine",
    "EPUBMetadata",
    "EPUBChapter",
    "EdgeTTSClient",
    "EdgeTTSHttpClient",
    "EdgeTTSProtocol",
    "TTSChunk",
    "VoiceInfo",
]

# 导出名 -> (子模块, 属性名)
_EXPORTS: dict[str, tuple[str, str]] = {
    "ChapterEngine": ("src.engines.chapter_engine", "ChapterEngine"),
    "ChapterInfo": ("src.engines.chapter_engine", "ChapterInfo"),
    "EdgeTTSClient": ("src.engines.client_base", "EdgeTTSClient"),
    "EPUBChapter": ("src.engines.epub_engine", "EPUBChapter"),
    "EPUBEngine": ("src.engines.epub_engine", "EPUBEngine"),
    "EPUBMetadata": ("src.engines.epub_engine", "EPUBMetadata"),
    "EdgeTTSHttpClient": ("src.engines.http_client", "EdgeTTSHttpClient"),
    "TTSEngine": ("src.engines.tts_engine", "TTSEngine"),
    "TTSEngineConfig": ("src.engines.tts_engine", "TTSEngineConfig"),
    "EdgeTTSProtocol": ("src.engines.tts_types", "EdgeTTSProtocol"),
    "TTSChunk": ("src.engines.tts_types", "TTSChunk"),
    "VoiceInfo": ("src.engines.tts_types", "VoiceInfo"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    value = getattr(importlib.import_module(module_name), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
