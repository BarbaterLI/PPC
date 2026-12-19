"""Text segmentation module.

Splits long text into smaller segments suitable for TTS processing,
with intelligent boundary detection at punctuation marks.

Phase 1 升级：
* 引入 :class:`SplitStrategy` 枚举与 :class:`BaseSegmentStrategy` 抽象类
* 提供四种策略: ``length`` / ``punctuation`` / ``hybrid`` / ``chapter_aware``
* OOV / 控制字符过滤
* 白名单字符保护 (数学符号、表情占位)
"""

from __future__ import annotations

import logging
import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Iterable
from enum import Enum
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from src.config import TTSConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 字符集定义
# ---------------------------------------------------------------------------

# C0/C1 控制字符（保留 \t \n \r 作为行分隔）
_CONTROL_CHARS = re.compile(
    r"[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]"
)

# OOV 字符判定：非中日韩英欧字符 + 非中文标点 + 非白名单
_NON_PRINTABLE = re.compile(r"[\u0000-\u001F\u007F-\u009F]")

# ``sanitize`` 快速路径：绝不会被控制字符/OOV 过滤命中的字符集合。
# 覆盖常见 CJK 汉字/假名/韩文、ASCII 可打印 + \t\n\r、常用中文标点。
# 其余字符（含控制符、格式符、未分配码位）仍走原逐字符判定，语义逐字节一致。
# 不变式由 tests/unit/text/test_segmenter_sanitize_fast.py 对区间逐字符验证。
_SAFE_SANITIZE_CHARS = (
    r"\t\n\r\x20-\x7e"
    r"\u2000-\u200a"
    r"\u2010-\u2027"
    r"\u3000-\u303f"
    r"\u3040-\u30ff"
    r"\u3400-\u4dbf"
    r"\u4e00-\u9fff"
    r"\uac00-\ud7af"
    r"\uf900-\ufaff"
    r"\uff01-\uff60"
)
_UNSAFE_SANITIZE_RE = re.compile(f"[^{_SAFE_SANITIZE_CHARS}]")


# 默认白名单字符 (数学符号、表情占位、emoji 等)
DEFAULT_WHITELIST_CHARS: set[str] = set(
    "±×÷·°′″‰‱℃℉←→↑↓↔↕⇒⇔√∛∜∞∠∽≅≈≡≠≤≥⊂⊃⊆⊇∩∪∧∨¬∃∀∑∏∫∮∝"
    "αβγδεζηθικλμνξοπρστυφχψω"
    "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
    "①②③④⑤⑥⑦⑧⑨⑩"
    "■□▲△▼▽◆◇○●★☆♥♦♣♠♪♫"
    "🤖😀😁😂🤣😃😄😅😆😉😊😋😎😍😘🥰😗😙😚🙂🤗🤩🤔🤨😐😑😶🙄😏😣😥😮🤐😯😪😫😴😌😛😜😝🤤"
    "👋🤚🖐✋🖖👌🤌🤏✌🤞🤟🤘🤙👈👉👆🖕👇☝👍👎✊👊🤛🤜👏🙌👐🤲🤝🙏✍"
    "💰💵💴💶💷💸💳💎⚙🔧🔨⚒🛠⚔🔪"
)

# 默认替换占位符
DEFAULT_OOV_PLACEHOLDER = "·"

# 默认控制字符替换占位符
DEFAULT_CONTROL_PLACEHOLDER = ""

DEFAULT_PUNCTUATIONS: list[str] = [
    "。",
    "！",
    "？",
    "；",
    "，",
    "、",
    "……",
    "——",
    ".",
    "!",
    "?",
    ";",
    ",",
    "\n",
]


# ---------------------------------------------------------------------------
# 策略枚举
# ---------------------------------------------------------------------------


class SplitStrategy(str, Enum):
    """分段策略枚举"""

    LENGTH = "length"
    PUNCTUATION = "punctuation"
    HYBRID = "hybrid"
    CHAPTER_AWARE = "chapter_aware"


# ---------------------------------------------------------------------------
# 抽象基类
# ---------------------------------------------------------------------------


class BaseSegmentStrategy(ABC):
    """分段策略抽象基类。

    实现需要：
    * :meth:`split` 返回切分好的段列表
    * :meth:`validate` 校验输入文本是否可处理
    """

    name: str = "base"

    @abstractmethod
    def split(self, text: str, max_length: int) -> list[str]:
        """将 *text* 切分为不超过 *max_length* 字符的段列表"""

    def validate(self, text: str) -> bool:
        """返回 *text* 是否可处理 (默认实现: 非空字符串)"""
        return bool(text and text.strip())


# ---------------------------------------------------------------------------
# 具体策略
# ---------------------------------------------------------------------------


class LengthStrategy(BaseSegmentStrategy):
    """纯长度分段: 在 *max_length* 处硬切分。"""

    name = "length"

    def __init__(
        self,
        punctuations: list[str] | None = None,
        min_segment_length: int = 100,
        separator: str = "\n",
    ) -> None:
        # 纯长度策略不依赖标点/最小段长/分隔符, 但需要接受这些 kwargs
        # 以便 :meth:`TextSegmenter.get_strategy_impl` 统一构造所有策略。
        self._punctuations = punctuations
        self._min_length = min_segment_length
        self._separator = separator

    def split(self, text: str, max_length: int) -> list[str]:
        stripped = (text or "").strip()
        if not stripped:
            return []
        if len(stripped) <= max_length:
            return [stripped]

        segments: list[str] = []
        for i in range(0, len(stripped), max_length):
            piece = stripped[i : i + max_length].strip()
            if piece:
                segments.append(piece)
        return segments


def merge_short_segments(segments: list[str], max_length: int, min_length: int, separator: str = "\n") -> list[str]:
    """合并过短片段到前一片段（全库唯一定义）。

    合并条件：合并后不超 *max_length*（含分隔符），且当前片段短于 *min_length*。
    """
    if len(segments) <= 1:
        return segments
    merged: list[str] = []
    current: str | None = None
    for segment in segments:
        should_merge = (
            current is not None
            and len(current) + len(segment) + 1 <= max_length
            and len(segment) < min_length
        )
        if should_merge:
            assert current is not None
            current += separator + segment
        else:
            if current is not None:
                merged.append(current)
            current = segment
    if current is not None:
        merged.append(current)
    return merged


class PunctuationStrategy(BaseSegmentStrategy):
    """基于标点的分段: 在最近的标点处切分。"""

    name = "punctuation"

    def __init__(
        self,
        punctuations: list[str] | None = None,
        min_segment_length: int = 100,
        separator: str = "\n",
    ) -> None:
        self._punctuations = punctuations or list(DEFAULT_PUNCTUATIONS)
        self._min_length = min_segment_length
        self._separator = separator

    def split(self, text: str, max_length: int) -> list[str]:
        stripped = (text or "").strip()
        if not stripped:
            return []
        if len(stripped) <= max_length:
            return [stripped]
        return merge_short_segments(
            self._chunk_text(stripped, max_length),
            max_length,
            self._min_length,
            self._separator,
        )

    def _chunk_text(self, text: str, max_length: int) -> list[str]:
        segments: list[str] = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + max_length, text_len)
            if end < text_len:
                split_point = self._find_split_point(text, start, end)
                if split_point > start:
                    end = split_point
            segment = text[start:end].strip()
            if segment:
                segments.append(segment)
            start = end
        return segments

    def _find_split_point(self, text: str, start: int, end: int) -> int:
        if end - start < 2 * self._min_length:
            for i in range(end - 1, start, -1):
                if text[i] in self._punctuations:
                    return i + 1
            return end
        search_start = max(end - self._min_length, start + self._min_length)
        for i in range(end - 1, search_start - 1, -1):
            if text[i] in self._punctuations:
                return i + 1
        return end


class HybridStrategy(PunctuationStrategy):
    """混合策略: 优先标点切分, 超长时退化到长度切分。"""

    name = "hybrid"

    def split(self, text: str, max_length: int) -> list[str]:
        segments = super().split(text, max_length)
        if not segments:
            return segments
        # 如果任何一段仍超过 max_length (标点稀少), 使用 LengthStrategy 再次切分
        length_strategy = LengthStrategy()
        result: list[str] = []
        for seg in segments:
            if len(seg) > max_length:
                result.extend(length_strategy.split(seg, max_length))
            else:
                result.append(seg)
        return result


# 中文/英文/日文常见章节标题
_CHAPTER_PATTERNS = [
    re.compile(r"^第\s*[一二两三四五六七八九十百千万亿\d零〇]+[\s]*[章篇章节回集部卷]"),
    re.compile(r"^Chapter\s+\d+", re.IGNORECASE),
    re.compile(r"^Part\s+\d+", re.IGNORECASE),
    re.compile(r"^(Prologue|Epilogue|序章|序|引子|后记|前言|附录)\b", re.IGNORECASE),
    re.compile(r"^[\(（][一二三四五六七八九十百千万亿\d零〇]+[\)）]"),
    re.compile(r"^\d+[\.\s\u3000]+"),
    re.compile(r"^第\s*\d+[話は]", re.IGNORECASE),  # 日文
]


class ChapterAwareStrategy(HybridStrategy):
    """章节感知策略: 在章节标题前优先切分, 并保留章节标题到下一段头部。"""

    name = "chapter_aware"

    def __init__(
        self,
        punctuations: list[str] | None = None,
        min_segment_length: int = 100,
        separator: str = "\n",
        chapter_patterns: Iterable[str] | None = None,
    ) -> None:
        super().__init__(punctuations, min_segment_length, separator)
        if chapter_patterns is not None:
            self._chapter_patterns = [re.compile(p) for p in chapter_patterns]
        else:
            self._chapter_patterns = list(_CHAPTER_PATTERNS)

    def _is_chapter_heading(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False
        return any(p.match(stripped) for p in self._chapter_patterns)

    def split(self, text: str, max_length: int) -> list[str]:
        # 先识别章节边界
        if not text or not text.strip():
            return []
        lines = text.splitlines()
        boundaries: list[int] = []
        for i, line in enumerate(lines):
            if self._is_chapter_heading(line):
                boundaries.append(i)
        if not boundaries or len(boundaries) <= 1:
            # 没有可识别的章节 → 退化到 HybridStrategy
            return super().split(text, max_length)
        # 按章节切分
        chapters: list[str] = []
        for idx, start_line in enumerate(boundaries):
            end_line = boundaries[idx + 1] if idx + 1 < len(boundaries) else len(lines)
            chapter_text = "\n".join(lines[start_line:end_line]).strip()
            if chapter_text:
                chapters.append(chapter_text)
        # 每个章节内部继续按 Hybrid 切分
        result: list[str] = []
        for ch in chapters:
            if len(ch) <= max_length:
                result.append(ch)
            else:
                result.extend(super().split(ch, max_length))
        return result


_STRATEGY_REGISTRY: dict = {}


def _register_default_strategies() -> None:
    """注册默认分段策略 (幂等, 可重复调用)。

    模块导入时不再产生注册副作用; 策略在 :class:`TextSegmenter` 构造时
    自动装配。
    """
    if _STRATEGY_REGISTRY:
        return
    _STRATEGY_REGISTRY[SplitStrategy.LENGTH] = LengthStrategy
    _STRATEGY_REGISTRY[SplitStrategy.PUNCTUATION] = PunctuationStrategy
    _STRATEGY_REGISTRY[SplitStrategy.HYBRID] = HybridStrategy
    _STRATEGY_REGISTRY[SplitStrategy.CHAPTER_AWARE] = ChapterAwareStrategy


# ---------------------------------------------------------------------------
# 主分段器
# ---------------------------------------------------------------------------


class TextSegmenter:
    """文本分段器。

    Phase 1 升级：支持多种分段策略 (length / punctuation / hybrid / chapter_aware)
    并内置 OOV/控制字符过滤与白名单字符保护。
    """

    DEFAULT_MIN_LENGTH = 100
    DEFAULT_SEPARATOR = "\n"

    def __init__(
        self,
        punctuations: list[str] | None = None,
        min_segment_length: int = DEFAULT_MIN_LENGTH,
        separator: str = DEFAULT_SEPARATOR,
        *,
        strategy: SplitStrategy = SplitStrategy.HYBRID,
        whitelist_chars: Iterable[str] | None = None,
        oov_placeholder: str = DEFAULT_OOV_PLACEHOLDER,
        control_placeholder: str = DEFAULT_CONTROL_PLACEHOLDER,
        strip_oov: bool = False,
        strip_control: bool = True,
    ) -> None:
        # 装配默认策略 (幂等), 保证不依赖 import 时的注册副作用。
        _register_default_strategies()
        self._punctuations = punctuations or list(DEFAULT_PUNCTUATIONS)
        self._min_length = min_segment_length
        self._separator = separator
        self._strategy = strategy
        self._whitelist_chars: set[str] = (
            set(whitelist_chars) if whitelist_chars is not None else set(DEFAULT_WHITELIST_CHARS)
        )
        self._oov_placeholder = oov_placeholder
        self._control_placeholder = control_placeholder
        self._strip_oov = strip_oov
        self._strip_control = strip_control

    # ------------------------------------------------------------------
    # 策略管理
    # ------------------------------------------------------------------

    @property
    def strategy(self) -> SplitStrategy:
        return self._strategy

    def set_strategy(self, strategy: SplitStrategy) -> None:
        """设置当前分段策略。"""
        if strategy not in _STRATEGY_REGISTRY:
            raise ValueError(f"未知分段策略: {strategy}")
        self._strategy = strategy

    def get_strategy_impl(self) -> BaseSegmentStrategy:
        """获取当前策略的实现实例。"""
        cls = _STRATEGY_REGISTRY[self._strategy]
        return cast(
            BaseSegmentStrategy,
            cls(
                punctuations=self._punctuations,
                min_segment_length=self._min_length,
                separator=self._separator,
            ),
        )

    # ------------------------------------------------------------------
    # 字符过滤
    # ------------------------------------------------------------------

    def _is_oov_char(self, ch: str) -> bool:
        """判定一个字符是否为 OOV (out-of-vocabulary) 字符。

        白名单字符、数学符号、emoji 等不在 OOV 之列。
        """
        if ch in self._whitelist_chars:
            return False
        # 中日韩统一表意文字 → 保留
        if "\u4e00" <= ch <= "\u9fff":
            return False
        if "\u3040" <= ch <= "\u30ff":  # 平假名/片假名
            return False
        if "\uac00" <= ch <= "\ud7af":  # 韩文
            return False
        if "\u3400" <= ch <= "\u4dbf":  # 扩展 A
            return False
        if "\uf900" <= ch <= "\ufaff":  # 兼容汉字
            return False
        # 拉丁字母
        if ch.isascii() and (ch.isalnum() or ch.isspace() or ch in self._punctuations):
            return False
        # 标点
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("S") or cat.startswith("Z") or cat.startswith("N"):
            return False
        return not ch.isprintable()

    def _is_control_char(self, ch: str) -> bool:
        return bool(_CONTROL_CHARS.match(ch))

    def sanitize(self, text: str) -> str:
        """过滤控制字符和 OOV 字符。

        * 控制字符: 移除 (默认) 或替换为占位符
        * OOV 字符: 移除或替换为占位符
        * 白名单字符: 始终保留

        快速路径：正则（C 层）先定位所有可能被过滤的非安全字符；常见中文
        网文全部命中安全集合时直接原样返回，不再逐字符走 Python 回调。
        存在异常字符时只处理这些字符，安全片段原样拼接，结果与逐字符版一致。
        """
        if not text:
            return text
        if _UNSAFE_SANITIZE_RE.search(text) is None:
            return text

        out_chars: list[str] = []
        last = 0
        for match in _UNSAFE_SANITIZE_RE.finditer(text):
            out_chars.append(text[last : match.start()])
            ch = match.group(0)
            if self._is_control_char(ch):
                if not self._strip_control and self._control_placeholder:
                    out_chars.append(self._control_placeholder)
            elif self._is_oov_char(ch):
                if not self._strip_oov and self._oov_placeholder:
                    out_chars.append(self._oov_placeholder)
            else:
                out_chars.append(ch)
            last = match.end()
        out_chars.append(text[last:])
        return "".join(out_chars)

    # ------------------------------------------------------------------
    # 切分
    # ------------------------------------------------------------------

    def split(self, text: str, max_length: int) -> list[str]:
        """切分 *text*。"""
        if not text or not text.strip():
            return []
        sanitized = self.sanitize(text)
        stripped = sanitized.strip()
        if not stripped:
            return []
        if len(stripped) <= max_length:
            return [stripped]

        impl = self.get_strategy_impl()
        segments = impl.split(stripped, max_length)
        return merge_short_segments(segments, max_length, self._min_length, self._separator)

    # ------------------------------------------------------------------
    # 向后兼容
    # ------------------------------------------------------------------

    def set_punctuations(self, punctuations: list[str]) -> None:
        """Replace the set of punctuation marks used for split detection."""
        self._punctuations = punctuations

    def set_min_length(self, min_length: int) -> None:
        """Set the minimum segment length threshold."""
        self._min_length = min_length

    @classmethod
    def from_config(cls, config: TTSConfig) -> TextSegmenter:
        """Construct a TextSegmenter from a TTSConfig object.

        Note:
            ``TTSConfig`` 没有表达切分策略的字段 (``split_strategy`` /
            ``split_mode`` 等均不存在), 因此对 TTSConfig 而言 from_config
            固定使用 HYBRID 策略。原实现
            ``getattr(config, "split_strategy", "hybrid")`` 引用了不存在的
            字段、永远走 fallback (死分支), 已删除; 若未来在 TTSConfig
            增加策略字段, 再改为读取真实字段并保留
            ``SplitStrategy(...)`` 的 try/except ValueError 回退 HYBRID
            逻辑。
        """
        # TTSConfig 无策略字段 → 固定使用默认 HYBRID (见 docstring 说明)
        strategy = SplitStrategy.HYBRID
        return cls(
            punctuations=getattr(config, "punctuations", list(DEFAULT_PUNCTUATIONS)),
            min_segment_length=getattr(config, "min_segment_length", cls.DEFAULT_MIN_LENGTH),
            strategy=strategy,
        )


__all__ = [
    "TextSegmenter",
    "BaseSegmentStrategy",
    "SplitStrategy",
    "LengthStrategy",
    "PunctuationStrategy",
    "HybridStrategy",
    "ChapterAwareStrategy",
    "DEFAULT_PUNCTUATIONS",
    "DEFAULT_WHITELIST_CHARS",
    "merge_short_segments",
]
