"""活跃扩展访问桥（供 executors / distributed / engines 消费）。

背景
----
扩展体系早已定义了 12 种 :class:`~src.extensions.base.enums.ExtensionType` 与
对应接口，但宿主里**没有任何消费者**去取用它们：``get_split_strategies()`` /
``get_text_preprocessors()`` 等只有测试在调用，``AUDIO_CONVERTER`` 的
``TTSExecutor.register_audio_converter()`` 也没有任何生产调用方。结果是
「扩展加载成功、却永远不生效」的静默失败。

本模块提供**按类型取已启用扩展实例**的单一入口。宿主各层只需在**函数体内**
延迟导入本模块即可：

* 不引入模块级依赖，不触碰 ``engines ↛ extensions`` 的单向约束；
* 未安装任何扩展时返回空列表，宿主行为逐字节不变；
* 加载失败（扩展系统关闭 / auto_load=false / 扩展抛异常）一律降级为空列表，
  绝不让扩展问题阻断主流程——与项目里 cast.yml 加载失败、AI 标注失败的处理
  策略保持一致。

为何不在 loader 上直接加：loader 是「加载器」，被 CLI / Web 各持有一个实例；
本模块是「消费侧唯一入口」，保证同一进程内扩展只被加载一次，且各层不必关心
loader 生命周期。
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

# 进程内单例：loader 实例与按类型加载进度。
# - ``_loader``：已构造的 loader（门禁拒绝 / 加载失败时保持 None）；
# - ``_full_attempted``：是否已做过全量加载（或门禁拒绝/加载失败，后续直接复用结论）；
# - ``_attempted_types``：已尝试过加载的类型（成功时对应扩展已加载，失败则全量失败）。
_loader: Any | None = None
_full_attempted = False
_attempted_types: set[Any] = set()
_lock = threading.RLock()


def reset_active_extensions() -> None:
    """重置缓存（测试专用；让下一次取用重新加载扩展）。"""
    global _loader, _full_attempted
    with _lock:
        _loader = None
        _full_attempted = False
        _attempted_types.clear()


def _gate() -> tuple[bool, str]:
    """按配置判断是否允许加载扩展。返回 ``(允许, 原因)``。"""
    try:
        from .loader import (
            build_loader_from_config,
            extension_auto_load_by_config,
            extensions_enabled_by_config,
        )
    except Exception as exc:  # noqa: BLE001 - 扩展框架自身不可用
        return False, f"扩展框架不可用: {exc}"

    try:
        if not extensions_enabled_by_config():
            return False, "extensions.enabled=false"
        if not extension_auto_load_by_config():
            return False, "extensions.auto_load=false"
        if build_loader_from_config() is None:
            return False, "未配置扩展目录"
    except Exception as exc:  # noqa: BLE001 - 读取配置失败时按关闭处理
        return False, f"读取扩展配置失败: {exc}"
    return True, ""


def _build_loader() -> Any | None:
    """构造 loader（不做加载），失败返回 None。"""
    try:
        from .loader import build_loader_from_config

        return build_loader_from_config()
    except Exception as exc:  # noqa: BLE001
        logger.warning("构造扩展加载器失败: %s", exc)
        return None


async def load_active_extensions(extension_types: set[Any] | None = None) -> Any | None:
    """异步加载扩展（幂等）。

    ``extension_types`` 非空时按类型**按需加载**：只加载 manifest 声明类型命中
    这些类型的扩展（含依赖），其余扩展不 import——避免为了取一种类型而加载
    全部扩展（实测全量加载 2.4–3.0 s）。为 ``None`` 时全量加载（保持旧行为）。

    返回 loader；被配置拒绝或失败时返回 None。同一类型重复请求不会重复加载；
    后续请求其它类型时在已加载的 loader 上增量加载该类型。
    """
    global _loader, _full_attempted
    if _full_attempted:
        return _loader
    if extension_types is not None and extension_types <= _attempted_types:
        return _loader
    with _lock:
        if _full_attempted:
            return _loader
        if extension_types is None:
            pending: set[Any] | None = None
        else:
            pending = set(extension_types) - _attempted_types
            if not pending:
                return _loader

        allowed, reason = _gate()
        if not allowed:
            logger.debug("跳过扩展加载: %s", reason)
            _full_attempted = True
            _loader = None
            return None
        loader = _loader if _loader is not None else _build_loader()
        if loader is None:
            _full_attempted = True
            return None
        try:
            if pending is None:
                await loader.load_all_extensions()
            else:
                await loader.load_all_extensions(types=pending)
        except Exception as exc:  # noqa: BLE001 - 扩展问题不阻断主流程
            logger.warning("加载扩展失败，本次按无扩展运行: %s", exc)
            _full_attempted = True
            _loader = None
            return None
        _loader = loader
        if extension_types is None:
            _full_attempted = True
        else:
            _attempted_types.update(extension_types)
        return _loader


def load_active_extensions_sync(extension_types: set[Any] | None = None) -> Any | None:
    """同步加载扩展（幂等）。

    供同步调用方（``ChapterSplitter`` 等）使用。已有事件循环在跑时，
    在独立线程里新建事件循环执行加载，避免 ``asyncio.run`` 的
    "cannot be called from a running event loop"。
    """
    global _loader, _full_attempted
    if _full_attempted:
        return _loader
    if extension_types is not None and extension_types <= _attempted_types:
        return _loader

    try:
        asyncio.get_running_loop()
        running = True
    except RuntimeError:
        running = False

    if not running:
        try:
            return asyncio.run(load_active_extensions(extension_types))
        except Exception as exc:  # noqa: BLE001
            logger.warning("同步加载扩展失败: %s", exc)
            with _lock:
                _full_attempted = True
                _loader = None
            return None

    result: dict[str, Any] = {}

    def _runner() -> None:
        try:
            result["loader"] = asyncio.run(load_active_extensions(extension_types))
        except Exception as exc:  # noqa: BLE001
            result["error"] = exc

    thread = threading.Thread(target=_runner, name="ppc-ext-loader", daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        logger.warning("同步加载扩展失败: %s", result["error"])
        return None
    return result.get("loader")


def _instances_of(loader: Any, extension_type: Any) -> list[Any]:
    """从已加载扩展中筛出指定类型且已启用的实例。"""
    try:
        loaded = loader.get_loaded_extensions()
    except Exception as exc:  # noqa: BLE001
        logger.warning("读取已加载扩展失败: %s", exc)
        return []
    out: list[Any] = []
    for ext in loaded.values():
        try:
            if ext.metadata.extension_type != extension_type:
                continue
            if not getattr(ext, "enabled", True):
                continue
            out.append(ext)
        except Exception:  # noqa: BLE001 - 单个扩展的元数据异常不影响其余
            continue
    return out


async def aget_active_extensions(extension_type: Any) -> list[Any]:
    """异步取指定类型的已启用扩展实例（无扩展时返回空列表）。"""
    loader = await load_active_extensions({extension_type})
    if loader is None:
        return []
    return _instances_of(loader, extension_type)


def get_active_extensions(extension_type: Any) -> list[Any]:
    """同步取指定类型的已启用扩展实例（无扩展时返回空列表）。"""
    loader = load_active_extensions_sync({extension_type})
    if loader is None:
        return []
    return _instances_of(loader, extension_type)


def get_extension_type(value: str) -> Any | None:
    """按字符串取 :class:`ExtensionType`（未知取值返回 None，不抛异常）。"""
    try:
        from .base.enums import ExtensionType

        return ExtensionType(value)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# before_execute / after_execute 钩子派发
# ---------------------------------------------------------------------------


def _context_of(ext: Any) -> Any | None:
    """取扩展加载期由 loader 注入的上下文（未注入时返回 None）。"""
    return getattr(ext, "_context", None)


def _safe_hook(ext: Any, hook: str, *args: Any) -> None:
    """调用钩子，异常只记 warning（钩子不该拖垮宿主）。"""
    fn = getattr(ext, hook, None)
    if fn is None:
        return
    try:
        result = fn(*args)
        if asyncio.iscoroutine(result):
            # 同步路径遇到 async 钩子：扔到独立循环里跑完，避免 "never awaited"。
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                try:
                    asyncio.run(result)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("扩展 %s 的 %s 钩子执行失败: %s", _name_of(ext), hook, exc)
            else:
                result.close()
                logger.debug("扩展 %s 的 %s 是协程，钩子跳过", _name_of(ext), hook)
    except Exception as exc:  # noqa: BLE001
        logger.warning("扩展 %s 的 %s 钩子执行失败: %s", _name_of(ext), hook, exc)


async def _asafe_hook(ext: Any, hook: str, *args: Any) -> None:
    """异步调用钩子，异常只记 warning。"""
    fn = getattr(ext, hook, None)
    if fn is None:
        return
    try:
        result = fn(*args)
        if asyncio.iscoroutine(result):
            await result
    except Exception as exc:  # noqa: BLE001
        logger.warning("扩展 %s 的 %s 钩子执行失败: %s", _name_of(ext), hook, exc)


def _name_of(ext: Any) -> str:
    try:
        return str(ext.get_name())
    except Exception:  # noqa: BLE001
        return str(getattr(getattr(ext, "metadata", None), "name", type(ext).__name__))


def invoke_with_hooks(ext: Any, func: Any, *args: Any, **kwargs: Any) -> Any:
    """同步调用扩展能力，前后触发 ``before_execute`` / ``after_execute``。

    ``before_execute`` / ``after_execute`` 此前在 ``base/hooks.py`` 里定义了却
    从未被调用（生产代码零调用点），扩展作者实现它们没有任何效果。本函数把
    它们接到「宿主调用扩展能力」这一语义上。

    钩子异常一律只记 warning，不影响能力本身的返回值与异常语义。
    """
    ctx = _context_of(ext)
    if ctx is not None:
        _safe_hook(ext, "before_execute", ctx)
    try:
        result = func(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        if ctx is not None:
            _safe_hook(ext, "on_error", ctx, exc)
        raise
    if ctx is not None:
        _safe_hook(ext, "after_execute", ctx, result)
    return result


async def ainvoke_with_hooks(ext: Any, func: Any, *args: Any, **kwargs: Any) -> Any:
    """异步版 :func:`invoke_with_hooks`。``func`` 可为普通函数或协程函数。"""
    ctx = _context_of(ext)
    if ctx is not None:
        await _asafe_hook(ext, "before_execute", ctx)
    try:
        result = func(*args, **kwargs)
        if asyncio.iscoroutine(result):
            result = await result
    except Exception as exc:  # noqa: BLE001
        if ctx is not None:
            await _asafe_hook(ext, "on_error", ctx, exc)
        raise
    if ctx is not None:
        await _asafe_hook(ext, "after_execute", ctx, result)
    return result


__all__ = [
    "aget_active_extensions",
    "ainvoke_with_hooks",
    "get_active_extensions",
    "get_extension_type",
    "invoke_with_hooks",
    "load_active_extensions",
    "load_active_extensions_sync",
    "reset_active_extensions",
]
