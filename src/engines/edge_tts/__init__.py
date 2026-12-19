"""edge-tts allows you to use Microsoft Edge's online text-to-speech service without
needing Windows or the Edge browser."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "Communicate",
    "SubMaker",
    "exceptions",
    "__version__",
    "__version_info__",
    "VoicesManager",
    "list_voices",
]

# 导出名 -> (子模块, 属性名)：惰性导入，仅访问时加载对应子模块。
# ``communicate`` / ``voices`` 在旧实现中于包导入期即执行且各自创建
# module 级 SSL 上下文（Windows 上实测 ~1.5–1.9 s/个），任何只想取
# ``constants`` / ``drm`` / ``srt_composer`` 的调用方都会被拖慢 5 s+。
_EXPORTS: dict[str, tuple[str, str]] = {
    "Communicate": ("src.engines.edge_tts.communicate", "Communicate"),
    "SubMaker": ("src.engines.edge_tts.submaker", "SubMaker"),
    "VoicesManager": ("src.engines.edge_tts.voices", "VoicesManager"),
    "list_voices": ("src.engines.edge_tts.voices", "list_voices"),
    "exceptions": ("src.engines.edge_tts.exceptions", ""),
    "__version__": ("src.engines.edge_tts.version", "__version__"),
    "__version_info__": ("src.engines.edge_tts.version", "__version_info__"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    module = importlib.import_module(module_name)
    value = module if not attr else getattr(module, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
