"""切分流程的扩展接线（预处理器 / 自定义切分策略 / 后处理器 / 元数据）。

为什么单独成模块
----------------
``ChapterSplitter`` 是纯函数式的切分引擎（只吃内容、吐 ``ChapterInfo``），
``ChapterEngine``（EPUB）也在复用它。把扩展接线塞进 ``ChapterSplitter`` 会让
两个消费方都被迫加载扩展、且必须处理同步/异步加载的差异。

因此这里在**执行器层**（``SplitterExecutor``）做接线：切分引擎保持纯净，
扩展只是可选的前后置环节。没有任何扩展时本模块的四个 ``apply_*`` 全部是
零开销的空操作，行为与接线前逐字节一致。

契约对齐
--------
扩展侧接口（``src/extensions/base/interfaces/text.py``）用的是
``SplitSegment``（``start_pos``/``end_pos`` 为**字符偏移**），而宿主切分产物是
``ChapterInfo``（``start_line``/``end_line`` 为**行号**）。本模块提供双向转换，
并在转换时保持「无扩展则零改动」的语义。
"""

from __future__ import annotations

import logging
from typing import Any

from .chapter_types import ChapterInfo

logger = logging.getLogger(__name__)


def _extension_type(name: str) -> Any | None:
    from ..extensions.active import get_extension_type

    return get_extension_type(name)


def _active(name: str) -> list[Any]:
    """取指定类型的已启用扩展（无扩展/扩展系统关闭时为空列表）。"""
    try:
        from ..extensions.active import get_active_extensions

        ext_type = _extension_type(name)
        if ext_type is None:
            return []
        return get_active_extensions(ext_type)
    except Exception as exc:  # noqa: BLE001 - 扩展问题不阻断切分
        logger.warning("读取 %s 扩展失败: %s", name, exc)
        return []


def apply_text_preprocessors(content: str, context: dict[str, Any] | None = None) -> str:
    """按注册顺序跑文本预处理器，返回处理后的内容。

    单个预处理器抛异常时记 warning 并跳过该处理器（保留上一步结果），
    不让扩展拖垮切分——与项目里其它可选增强（cast.yml、AI 标注）一致。
    """
    ctx = context or {}
    for ext in _active("text_preprocessor"):
        try:
            processed = _invoke(ext, lambda c, _e=ext: _e.process(c, ctx), content)
        except Exception as exc:  # noqa: BLE001
            logger.warning("文本预处理器 %s 执行失败，已跳过: %s", _name_of(ext), exc)
            continue
        if isinstance(processed, str):
            content = processed
        else:
            logger.warning("文本预处理器 %s 返回非字符串，已忽略", _name_of(ext))
    return content


def apply_split_strategy(content: str, context: dict[str, Any] | None = None) -> list[ChapterInfo] | None:
    """用 SPLIT_STRATEGY 扩展切分；无可用扩展时返回 ``None``（调用方走内置切分）。

    多个策略扩展时取**第一个**（按加载顺序），其余记 warning——同时跑多套切分
    再合并没有明确语义，宁可只用一套。
    """
    strategies = _active("split_strategy")
    if not strategies:
        return None
    if len(strategies) > 1:
        names = [_name_of(s) for s in strategies]
        logger.warning("发现多个切分策略扩展 %s，仅使用 %s", names, names[0])

    strategy = strategies[0]
    ctx = context or {}
    try:
        segments = _invoke(strategy, lambda c, _s=strategy: _s.split(c, ctx), content)
    except Exception as exc:  # noqa: BLE001 - 回退内置切分
        logger.warning("切分策略扩展 %s 执行失败，回退内置切分: %s", _name_of(strategy), exc)
        return None
    if not segments:
        logger.warning("切分策略扩展 %s 未返回任何片段，回退内置切分", _name_of(strategy))
        return None
    try:
        return _segments_to_chapters(segments, content)
    except Exception as exc:  # noqa: BLE001
        logger.warning("切分策略扩展 %s 的结果无法转换为章节，回退内置切分: %s", _name_of(strategy), exc)
        return None


def apply_text_postprocessors(chapters: list[ChapterInfo], content: str, context: dict[str, Any] | None = None) -> list[ChapterInfo]:
    """按注册顺序跑文本后处理器（作用于片段列表）。"""
    ctx = context or {}
    postprocessors = _active("text_postprocessor")
    if not postprocessors:
        return chapters

    segments = _chapters_to_segments(chapters, content)
    changed = False
    for ext in postprocessors:
        try:
            result = _invoke(ext, lambda s_, _e=ext: _e.process(s_, ctx), segments)
        except Exception as exc:  # noqa: BLE001
            logger.warning("文本后处理器 %s 执行失败，已跳过: %s", _name_of(ext), exc)
            continue
        if isinstance(result, list) and result:
            segments = result
            changed = True
        else:
            logger.warning("文本后处理器 %s 返回空列表或非列表，已忽略", _name_of(ext))
    if not changed:
        return chapters
    try:
        return _segments_to_chapters(segments, content)
    except Exception as exc:  # noqa: BLE001 - 保留原始切分结果
        logger.warning("文本后处理器结果无法转换为章节，保留原切分: %s", exc)
        return chapters


def collect_metadata(content: str) -> dict[str, Any]:
    """汇总所有元数据提供者返回的元数据（后提供者覆盖先提供者的同名键）。"""
    merged: dict[str, Any] = {}
    for ext in _active("metadata_provider"):
        try:
            data = _invoke(ext, lambda c, _e=ext: _e.get_metadata(c), content)
        except Exception as exc:  # noqa: BLE001
            logger.warning("元数据提供者 %s 执行失败，已跳过: %s", _name_of(ext), exc)
            continue
        if isinstance(data, dict):
            merged.update(data)
        else:
            logger.warning("元数据提供者 %s 返回非字典，已忽略", _name_of(ext))
    return merged


# ---------------------------------------------------------------------------
# ChapterInfo <-> SplitSegment 双向转换
# ---------------------------------------------------------------------------


def _invoke(ext: Any, func: Any, *args: Any) -> Any:
    """调用扩展能力并触发 before_execute / after_execute 钩子（异常语义不变）。"""
    try:
        from ..extensions.active import invoke_with_hooks

        return invoke_with_hooks(ext, func, *args)
    except ImportError:  # 扩展框架不可用时直接调用
        return func(*args)


def _name_of(ext: Any) -> str:
    try:
        return str(ext.get_name())
    except Exception:  # noqa: BLE001
        return str(getattr(getattr(ext, "metadata", None), "name", type(ext).__name__))


def _line_starts(content: str) -> list[int]:
    """每一行起始字符偏移（用于行号 <-> 字符偏移互转）。"""
    starts = [0]
    idx = content.find("\n")
    while idx != -1:
        starts.append(idx + 1)
        idx = content.find("\n", idx + 1)
    return starts


def _pos_to_line(starts: list[int], pos: int) -> int:
    """字符偏移 → 行号（二分查找，O(log n)）。"""
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= pos:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _segments_to_chapters(segments: list[Any], content: str) -> list[ChapterInfo]:
    """SplitSegment 列表 → ChapterInfo 列表。

    扩展侧的 ``start_pos``/``end_pos`` 是字符偏移，这里换算成宿主要求的行号；
    偏移缺失或越界时退化为「用 content 切片重建正文」，保证不产生空章节。
    """
    starts = _line_starts(content)
    chapters: list[ChapterInfo] = []
    for i, seg in enumerate(segments):
        title = str(getattr(seg, "title", "") or f"chapter_{i + 1:03d}")
        seg_content = str(getattr(seg, "content", "") or "")
        start_pos = getattr(seg, "start_pos", None)
        end_pos = getattr(seg, "end_pos", None)

        if isinstance(start_pos, int) and isinstance(end_pos, int) and 0 <= start_pos < end_pos <= len(content):
            start_line = _pos_to_line(starts, start_pos)
            end_line = _pos_to_line(starts, end_pos)
            if not seg_content:
                seg_content = content[start_pos:end_pos]
        else:
            start_line, end_line = 0, len(starts) - 1

        chapters.append(
            ChapterInfo(
                index=i + 1,
                title=title,
                start_line=start_line,
                end_line=end_line,
                content=seg_content,
            )
        )
    return chapters


def _chapters_to_segments(chapters: list[ChapterInfo], content: str) -> list[Any]:
    """ChapterInfo 列表 → SplitSegment 列表（行号换算为字符偏移）。"""
    from ..extensions.base.interfaces.text import SplitSegment

    starts = _line_starts(content)
    total = len(content)
    segments: list[Any] = []
    for ch in chapters:
        start_pos = starts[ch.start_line] if 0 <= ch.start_line < len(starts) else 0
        end_pos = starts[ch.end_line] if 0 <= ch.end_line < len(starts) else total
        if end_pos <= start_pos:
            end_pos = total
        segments.append(
            SplitSegment(
                index=ch.index,
                title=ch.title,
                content=ch.content,
                start_pos=start_pos,
                end_pos=end_pos,
            )
        )
    return segments


__all__ = [
    "apply_split_strategy",
    "apply_text_postprocessors",
    "apply_text_preprocessors",
    "collect_metadata",
]
