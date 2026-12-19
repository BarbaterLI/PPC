"""Text normalization module.

Provides text formatting and standardization utilities
for preprocessing and cleaning input text.

Phase 1 升级：
* 引入 :class:`NormalizerRule` 协议与 :class:`RuleChain` 规则链
* 内置数字/日期/单位/英文缩写/特殊符号规则
* :meth:`apply` / :meth:`rollback` 接口
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

# P2-11: 内置（空白/换行/标点/空行/SSML）变换不可逆，apply 前把原文存成一条
# 特殊记录；rollback 见到该记录时直接返回快照，实现「完全还原」。
BUILTIN_PRE_RECORD_NAME = "__builtin_pre__"

# Precompiled regex patterns for performance
_SSML_XML_PATTERN = re.compile(
    r"<(?:speak|voice|prosody|break|emphasis|say-as|phonetic|audio|p|s|sub|mark|bookmark|lang|xml:[^>]*)[^>]*>",
    re.IGNORECASE,
)

_SELF_CLOSING_TAG_PATTERN = re.compile(r"<[^>]+/>")
_GENERIC_TAG_PATTERN = re.compile(r"<[^>]*>")
_WHITESPACE_PATTERN = re.compile(r"[ \t]+")
_MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")
_DIGIT_RUN_PATTERN = re.compile(r"\d+")
_DATE_PATTERN = re.compile(r"(\d{4})[-/年.](\d{1,2})[-/月.](\d{1,2})日?")
_TIME_PATTERN = re.compile(r"(\d{1,2}):(\d{2})")
_DECIMAL_PATTERN = re.compile(r"-?\d+\.\d+")
_ORDINAL_EN_PATTERN = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_UNIT_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)(kg|km|cm|mm|m|gb|mb|kb|tb|hz|khz|mhz|ghz|°c|℃|℉|元|块|毛|分|角|个|只|条|杯|碗|公里|米|厘米|毫米|千克|克|斤|两|秒|分钟|小时|天|周|月|年)\b",
    re.IGNORECASE,
)
_URL_PATTERN = re.compile(r"https?://[^\s]+", re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_HAS_DIGIT_RE = re.compile(r"\d")
# 行首/行尾空白（不含换行）：trim 快速判断是否整篇都无需 strip
_LINE_EDGE_WS_RE = re.compile(r"(?m)^[^\S\n]|[^\S\n]$")

# 英文缩写
_EN_ABBREVIATIONS = {
    "Mr.": "Mister",
    "Mrs.": "Misses",
    "Ms.": "Miss",
    "Dr.": "Doctor",
    "Prof.": "Professor",
    "St.": "Saint",
    "vs.": "versus",
    "etc.": "et cetera",
    "e.g.": "for example",
    "i.e.": "that is",
    "Inc.": "Incorporated",
    "Ltd.": "Limited",
    "Co.": "Company",
    "Corp.": "Corporation",
}


# ---------------------------------------------------------------------------
# 协议 & 规则链
# ---------------------------------------------------------------------------


@runtime_checkable
class NormalizerRule(Protocol):
    """规范化规则协议。"""

    name: str

    def apply(self, text: str) -> tuple[str, dict[str, Any]]:
        """对 *text* 应用规则，返回 ``(new_text, metadata)``。

        ``metadata`` 用于支持 :meth:`rollback` 时的精确还原。
        """

    def rollback(self, text: str, metadata: dict[str, Any]) -> str:
        """基于 *metadata* 将 *text* 还原到规则应用前的状态。"""


@dataclass
class RuleApplicationRecord:
    """单条规则应用记录。"""

    rule_name: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RuleChainResult:
    """规则链执行结果。"""

    text: str
    records: list[RuleApplicationRecord] = field(default_factory=list)

    def rollback(self) -> str:
        """按相反顺序回滚所有规则。

        保证边界：

        * 若 ``records`` 中存在 :data:`BUILTIN_PRE_RECORD_NAME` 快照记录
          （由 :meth:`TextNormalizer.apply` 在应用内置变换前插入），则直接
          返回该快照原文——此时是**完全还原**，结果与 ``apply`` 的输入逐字节
          一致（内置空白/换行/标点/空行变换本身不可逆，只能靠快照还原）。
        * 否则只回滚规则链，属于**尽力还原**：单条规则的回滚异常会被记录并
          跳过，自定义规则若 metadata 不足以还原，结果不保证与原文一致。
        """
        snapshot = self._builtin_snapshot()
        if snapshot is not None:
            return snapshot
        current = self.text
        for record in reversed(self.records):
            rule = _RULE_REGISTRY.get(record.rule_name)
            if rule is None:
                continue
            try:
                current = rule.rollback(current, record.metadata)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"规则 {record.rule_name} 回滚失败: {e}")
        return current

    def _builtin_snapshot(self) -> str | None:
        """取出内置预处理快照原文（不存在则返回 None）。"""
        for record in self.records:
            if record.rule_name == BUILTIN_PRE_RECORD_NAME:
                snapshot = record.metadata.get("text")
                if isinstance(snapshot, str):
                    return snapshot
        return None


# 全局规则注册表
_RULE_REGISTRY: dict[str, NormalizerRule] = {}


def register_rule(rule: NormalizerRule) -> None:
    """注册一个规范化规则。"""
    _RULE_REGISTRY[rule.name] = rule


def get_rule(name: str) -> NormalizerRule | None:
    return _RULE_REGISTRY.get(name)


# ---------------------------------------------------------------------------
# 内置规则
# ---------------------------------------------------------------------------

_DIGITS_CN = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]
_UNITS_CN = ["", "十", "百", "千"]
_BIG_UNITS_CN = ["", "万", "亿", "兆"]


def _convert_four_digits(n: int) -> str:
    """将 0..9999 范围整数转写为中文。"""
    if n == 0:
        return "零"
    digits = list(str(n))
    digits.reverse()
    parts: list[str] = []
    zero_pending = False
    for i, d in enumerate(digits):
        digit = int(d)
        if digit == 0:
            zero_pending = True
            continue
        if zero_pending and parts:
            parts.append("零")
            zero_pending = False
        unit = _UNITS_CN[i] if i < len(_UNITS_CN) else ""
        parts.append(_DIGITS_CN[digit] + unit)
    return "".join(reversed(parts))


def _convert_big_number(n: int) -> str:
    """将非负整数转写为中文 (支持万/亿/兆大单位)。"""
    if n == 0:
        return "零"
    groups: list[int] = []
    while n > 0:
        groups.append(n % 10000)
        n //= 10000
    parts: list[str] = []
    for i in range(len(groups) - 1, -1, -1):
        group = groups[i]
        if group == 0:
            continue
        unit = _BIG_UNITS_CN[i] if i < len(_BIG_UNITS_CN) else ""
        parts.append(_convert_four_digits(group) + unit)
    return "".join(parts)


def _int_to_cn(value: str) -> str:
    """将整数字符串转写为中文。"""
    if not value:
        return value
    negative = value.startswith("-")
    if negative:
        value = value[1:]
    if value == "0":
        return "负零" if negative else "零"
    n = int(value)
    if n < 10:
        cn = _DIGITS_CN[n]
    elif n < 20:
        cn = "十" + _DIGITS_CN[n - 10] if n > 10 else "十"
    else:
        cn = _convert_big_number(n)
    return ("负" + cn) if negative else cn


def _decimal_to_cn(value: str) -> str:
    """将整数字符串或小数字符串转写为中文（``"5"`` -> 五，``"5.5"`` -> 五点五）。

    S3: ``_UNIT_PATTERN`` 明确匹配 ``\\d+(?:\\.\\d+)?``，但 ``_int_to_cn`` 只接受
    整数；小数一旦进入 ``int()`` 就抛 ``ValueError``，异常冒泡后被 RuleChain
    整条跳过（该文本内所有单位都无法换算）。此处按"整数部分按数值读、小数
    部分逐位读"处理，与 TTS 中文读法一致（5.50 -> 五点五零）。
    """
    if "." not in value:
        return _int_to_cn(value)
    negative = value.startswith("-")
    if negative:
        value = value[1:]
    integer_part, _, fraction_part = value.partition(".")
    int_cn = _int_to_cn(integer_part) if integer_part else "零"
    frac_cn = "".join(_DIGITS_CN[int(d)] for d in fraction_part if d.isdigit())
    return ("负" if negative else "") + int_cn + "点" + frac_cn


@dataclass
class NumberRule:
    """数字规则: 将阿拉伯数字转写为中文读法 (支持整数/小数/负数)。"""

    name: str = "number"
    gate_key: str = "digit"

    def can_apply(self, text: str) -> bool:
        """快速门控：无阿拉伯数字时不可能命中。"""
        return _HAS_DIGIT_RE.search(text) is not None

    def apply(self, text: str) -> tuple[str, dict[str, Any]]:
        if not text:
            return text, {}
        replacements: list[dict[str, str]] = []

        def _replace_int(match: re.Match) -> str:
            token = match.group(0)
            cn = _int_to_cn(token)
            replacements.append({"original": token, "replacement": cn})
            return cn

        new_text = _DIGIT_RUN_PATTERN.sub(_replace_int, text)
        return new_text, {"replacements": replacements}

    def rollback(self, text: str, metadata: dict[str, Any]) -> str:
        for item in reversed(metadata.get("replacements", [])):
            text = text.replace(item["replacement"], item["original"], 1)
        return text

    def _int_to_cn(self, value: str) -> str:
        return _int_to_cn(value)


@dataclass
class DateRule:
    """日期规则: 标准化 ``YYYY-MM-DD`` / ``YYYY年MM月DD日`` 等格式。"""

    name: str = "date"
    gate_key: str = "digit"

    def can_apply(self, text: str) -> bool:
        """快速门控：日期格式必须含数字。"""
        return _HAS_DIGIT_RE.search(text) is not None

    def apply(self, text: str) -> tuple[str, dict[str, Any]]:
        if not text:
            return text, {}
        replacements: list[dict[str, str]] = []

        def _replace(match: re.Match[str]) -> str:
            token: str = match.group(0)
            try:
                year = int(match.group(1))
                month = int(match.group(2))
                day = int(match.group(3))
                cn = f"{_int_to_cn(str(year))}年{_int_to_cn(str(month))}月{_int_to_cn(str(day))}日"
            except Exception:  # noqa: BLE001
                return token
            replacements.append({"original": token, "replacement": cn})
            return cn

        new_text = _DATE_PATTERN.sub(_replace, text)
        return new_text, {"replacements": replacements}

    def rollback(self, text: str, metadata: dict[str, Any]) -> str:
        for item in reversed(metadata.get("replacements", [])):
            text = text.replace(item["replacement"], item["original"], 1)
        return text


@dataclass
class UnitRule:
    """单位规则: 将数字+单位 (kg, cm, 元, 块, etc.) 拆分。"""

    name: str = "unit"
    gate_key: str = "digit"

    def can_apply(self, text: str) -> bool:
        """快速门控：单位格式必须含数字。"""
        return _HAS_DIGIT_RE.search(text) is not None

    def apply(self, text: str) -> tuple[str, dict[str, Any]]:
        if not text:
            return text, {}
        replacements: list[dict[str, str]] = []

        def _replace(match: re.Match) -> str:
            number = match.group(1)
            unit = match.group(2)
            token = match.group(0)
            try:
                # S3: 支持小数（5.5kg -> 五点五kg）。触发条件：数字部分含小数点；
                # 后果（修复前）：int("5.5") 抛 ValueError → 整条 UnitRule 被
                # RuleChain 捕获并 continue，同一段文本里所有可换算单位一起失效。
                cn_num = _decimal_to_cn(number)
            except Exception as e:  # noqa: BLE001
                # 单个匹配失败只保留该片段原文，不影响同段文本的其它匹配。
                logger.debug(f"单位规则匹配 {token!r} 转换失败，保留原文: {e}")
                return token
            replacement = f"{cn_num}{unit}"
            replacements.append({"original": token, "replacement": replacement})
            return replacement

        new_text = _UNIT_PATTERN.sub(_replace, text)
        return new_text, {"replacements": replacements}

    def rollback(self, text: str, metadata: dict[str, Any]) -> str:
        for item in reversed(metadata.get("replacements", [])):
            text = text.replace(item["replacement"], item["original"], 1)
        return text


@dataclass
class EnglishAbbrevRule:
    """英文缩写规则: Mr. / Dr. / etc. 展开。"""

    name: str = "english_abbrev"
    gate_key: str = "dot"

    def can_apply(self, text: str) -> bool:
        """快速门控：内置英文缩写均以 ``.`` 结尾。"""
        return "." in text

    def apply(self, text: str) -> tuple[str, dict[str, Any]]:
        if not text:
            return text, {}
        replacements: list[dict[str, str]] = []
        new_text = text
        for abbr, full in _EN_ABBREVIATIONS.items():
            if abbr in new_text:
                new_text = new_text.replace(abbr, full, 1)
                replacements.append({"original": abbr, "replacement": full})
        return new_text, {"replacements": replacements}

    def rollback(self, text: str, metadata: dict[str, Any]) -> str:
        for item in reversed(metadata.get("replacements", [])):
            text = text.replace(item["replacement"], item["original"], 1)
        return text


@dataclass
class SpecialSymbolRule:
    """特殊符号规则: 邮箱/URL/序数词 (1st, 2nd) 标准化。"""

    name: str = "special_symbol"
    gate_key: str = "special_symbol"

    def can_apply(self, text: str) -> bool:
        """快速门控：URL 需 ``:``、邮箱需 ``@``、序数词需数字。"""
        return "@" in text or ":" in text or _HAS_DIGIT_RE.search(text) is not None

    def apply(self, text: str) -> tuple[str, dict[str, Any]]:
        if not text:
            return text, {}
        replacements: list[dict[str, str]] = []

        def _url_replace(match: re.Match) -> str:
            token = match.group(0)
            replacement = "链接"
            replacements.append({"original": token, "replacement": replacement})
            return replacement

        def _email_replace(match: re.Match) -> str:
            token = match.group(0)
            replacement = "邮箱地址"
            replacements.append({"original": token, "replacement": replacement})
            return replacement

        new_text = _URL_PATTERN.sub(_url_replace, text)
        new_text = _EMAIL_PATTERN.sub(_email_replace, new_text)

        def _ord_replace(match: re.Match) -> str:
            token = match.group(0)
            num = match.group(1)
            ord_map = {
                "1": "first",
                "2": "second",
                "3": "third",
                "5": "fifth",
                "8": "eighth",
                "9": "ninth",
                "12": "twelfth",
            }
            word = ord_map.get(num, f"{num}th")
            replacement = word
            replacements.append({"original": token, "replacement": replacement})
            return replacement

        new_text = _ORDINAL_EN_PATTERN.sub(_ord_replace, new_text)
        return new_text, {"replacements": replacements}

    def rollback(self, text: str, metadata: dict[str, Any]) -> str:
        for item in reversed(metadata.get("replacements", [])):
            text = text.replace(item["replacement"], item["original"], 1)
        return text


def register_default_rules() -> None:
    """注册内置规则 (按名称幂等, 可重复调用)。

    模块导入时不再产生注册副作用; 默认规则在 :class:`RuleChain` 构造时
    自动装配, 调用方也可显式调用本函数完成注册。

    **顺序关键**：具体规则（date/unit/special_symbol 的 ``\\d+`` 模式）必须
    排在通用的 number **之前**。若 number 先跑，它会把所有数字转成中文，
    后续规则的 ``\\d+`` 模式永不匹配——日期被错误规范成「二千零二十四-一-五」
    （含连字符，TTS 读起来极不自然）而非「二千零二十四年一月五日」。
    """
    default_rules: tuple[NormalizerRule, ...] = (
        DateRule(),           # 需原始数字 (YYYY-MM-DD / YYYY年MM月DD日)
        UnitRule(),           # 需原始数字 (5kg / 5公斤)
        SpecialSymbolRule(),  # 序数需原始数字 (1st/2nd/3rd)
        EnglishAbbrevRule(),  # 与数字无关
        NumberRule(),         # 通用数字转写——必须最后跑
    )
    for rule in default_rules:
        if rule.name not in _RULE_REGISTRY:
            _RULE_REGISTRY[rule.name] = rule


class RuleChain:
    """规范化规则链。"""

    def __init__(self, rule_names: list[str] | None = None) -> None:
        # 装配默认规则 (幂等), 保证不依赖 import 时的注册副作用。
        register_default_rules()
        if rule_names is None:
            self._rules: list[NormalizerRule] = list(_RULE_REGISTRY.values())
        else:
            self._rules = [_RULE_REGISTRY[name] for name in rule_names if name in _RULE_REGISTRY]

    def add(self, rule: NormalizerRule) -> None:
        """追加一条规则。"""
        register_rule(rule)
        if rule not in self._rules:
            self._rules.append(rule)

    def remove(self, name: str) -> bool:
        """按名称移除规则。"""
        before = len(self._rules)
        self._rules = [r for r in self._rules if r.name != name]
        return len(self._rules) < before

    def apply(self, text: str) -> RuleChainResult:
        """依次应用所有规则，返回带 records 的结果。"""
        records: list[RuleApplicationRecord] = []
        current = text
        for rule in self._rules:
            try:
                new_text, metadata = rule.apply(current)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"规则 {rule.name} 应用失败: {e}")
                continue
            records.append(RuleApplicationRecord(rule_name=rule.name, metadata=metadata))
            current = new_text
        return RuleChainResult(text=current, records=records)

    def apply_text(self, text: str) -> str:
        """只返回最终文本的轻量路径（不构造 records，供 TTS 热路径）。

        与 :meth:`apply` 的文本结果逐字节一致：
        * 规则若实现可选的 ``can_apply(text)`` 门控且返回 False 时跳过
          （不可能命中的规则不再做全量正则扫描）；
        * 不保存每条规则的 metadata / ``RuleApplicationRecord`` 列表。
        需要 rollback 语义时仍应调用 :meth:`apply`。
        """
        current = text
        gate_cache: dict[tuple[int, str], bool] = {}
        for rule in self._rules:
            can_apply = getattr(rule, "can_apply", None)
            if can_apply is not None:
                gate_key = getattr(rule, "gate_key", None)
                cache_key = (id(current), gate_key) if gate_key is not None else None
                if cache_key is not None and cache_key in gate_cache:
                    allowed = gate_cache[cache_key]
                else:
                    try:
                        allowed = bool(can_apply(current))
                    except Exception:  # noqa: BLE001 - 门控异常按可应用处理
                        allowed = True
                    if cache_key is not None:
                        gate_cache[cache_key] = allowed
                if not allowed:
                    continue
            try:
                new_text, _metadata = rule.apply(current)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"规则 {rule.name} 应用失败: {e}")
                continue
            current = new_text
        return current

    def __iter__(self):
        return iter(self._rules)


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


@dataclass
class TextNormalizationConfig:
    """规范化开关配置（默认与旧 7 布尔参数一致）。"""

    enable_whitespace_normalization: bool = True
    enable_linebreak_normalization: bool = True
    enable_punctuation_normalization: bool = True
    enable_trim_whitespace: bool = True
    enable_empty_line_normalization: bool = True
    enable_ssml_xml_cleaning: bool = False
    max_consecutive_empty_lines: int = 2


_FULLWIDTH_TO_HALFWIDTH: dict[str, str] = {
    "\uff0c": ",",
    "\u3002": ".",
    "\uff01": "!",
    "\uff1f": "?",
    "\uff1b": ";",
    "\uff1a": ":",
    "\uff08": "(",
    "\uff09": ")",
    "\u3010": "[",
    "\u3011": "]",
    "\u300c": "\u201c",
    "\u300d": "\u201d",
    "\u300e": "\u2018",
    "\u300f": "\u2019",
    "\u3001": ",",
    "\u2026": "...",
    "\u2014": "\u2014",
    "\u3008": "<",
    "\u3009": ">",
    "\u3000": " ",
}
# 仅匹配映射表键的全角标点：str.translate(dict) 会逐码位做 Python 级
# 字典查找（1.75M 字实测 0.44 s）；改成单次 C 层正则扫描 + 命中回调。
_FULLWIDTH_PUNCT_RE = re.compile(
    "[" + "".join(re.escape(ch) for ch in _FULLWIDTH_TO_HALFWIDTH) + "]"
)


class TextNormalizer:
    """规范化文本。

    支持空白/换行/标点/SSML 处理；并通过 :class:`RuleChain` 提供数字/日期/
    单位/英文缩写/特殊符号等可插拔规则。
    """

    def __init__(
        self,
        config: TextNormalizationConfig | None = None,
        **kwargs: Any,
    ) -> None:
        if config is None:
            fields = TextNormalizationConfig.__dataclass_fields__
            config = TextNormalizationConfig(
                **{k: kwargs[k] for k in fields if k in kwargs}
            )
        self.enable_whitespace_normalization = config.enable_whitespace_normalization
        self.enable_linebreak_normalization = config.enable_linebreak_normalization
        self.enable_punctuation_normalization = config.enable_punctuation_normalization
        self.enable_trim_whitespace = config.enable_trim_whitespace
        self.enable_empty_line_normalization = config.enable_empty_line_normalization
        self.enable_ssml_xml_cleaning = config.enable_ssml_xml_cleaning
        self.max_consecutive_empty_lines = config.max_consecutive_empty_lines
        self._rule_chain: RuleChain = kwargs.get("rule_chain") or RuleChain()

    _FULL_WIDTH_TO_HALF_WIDTH = _FULLWIDTH_TO_HALFWIDTH

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    def normalize(self, text: str) -> str:
        """向后兼容: 仅返回字符串。

        热路径快速版：与 ``apply(text).text`` 结果一致，但不构造 rollback
        快照/规则 records，并按字符特征跳过不可能命中的内置变换与规则。
        """
        if not text:
            return text
        result = self._apply_builtin_transforms(text)
        return self._rule_chain.apply_text(result)

    def apply(self, text: str) -> RuleChainResult:
        """应用所有启用的变换，返回带 records 的结果。

        records 的首项固定为 :data:`BUILTIN_PRE_RECORD_NAME` 快照记录（保存
        原始输入），使 :meth:`rollback` 能「完全还原」内置规范化。
        """
        if not text:
            return RuleChainResult(text=text, records=[])
        result = self._apply_builtin_transforms(text)
        # 应用规则链
        chain_result = self._rule_chain.apply(result)
        # 将内置 records 合并进去以便 rollback
        chain_result.records.insert(
            0,
            RuleApplicationRecord(
                rule_name=BUILTIN_PRE_RECORD_NAME,
                metadata={"text": text},
            ),
        )
        return chain_result

    def _apply_builtin_transforms(self, text: str) -> str:
        """按固定顺序执行内置文本规范化，返回变换后的文本。"""
        result = text
        if self.enable_ssml_xml_cleaning:
            result = self.clean_ssml_xml(result)

        if self.enable_linebreak_normalization and "\r" in result:
            result = self.normalize_linebreaks(result)

        if self.enable_punctuation_normalization:
            result = self.normalize_punctuations(result)

        # 空白正则 ``[ \t]+`` 只在存在 tab 或连续空格时才会改变文本
        if self.enable_whitespace_normalization and ("\t" in result or "  " in result):
            result = self.normalize_whitespace(result)

        if self.enable_trim_whitespace or self.enable_empty_line_normalization:
            result = self._trim_and_collapse_lines(result)
        return result

    def _trim_and_collapse_lines(self, text: str) -> str:
        """融合 trim_whitespace 与 normalize_empty_lines，单次分行完成。

        与依次调用 :meth:`trim_whitespace` + :meth:`normalize_empty_lines`
        结果逐字节一致；无行边界空白且无超限空行时直接返回原文，省去
        重建字符串。
        """
        do_trim = self.enable_trim_whitespace
        do_empty = self.enable_empty_line_normalization
        if not do_trim and not do_empty:
            return text

        need_trim = do_trim and _LINE_EDGE_WS_RE.search(text) is not None
        if not need_trim and not do_empty:
            return text

        max_empty = self.max_consecutive_empty_lines
        if not need_trim and do_empty and "\n" in text:
            # 空行折叠只有在首/尾空行或连续空行超过上限时才会改变文本：
            # 内部 k 个连续换行 = k-1 个空行，超限需 >= max_empty + 2 个换行。
            worst_run = "\n" * (max_empty + 2)
            if (
                not text.startswith("\n")
                and not text.endswith("\n")
                and worst_run not in text
            ):
                return text

        lines = text.split("\n")
        out: list[str] = []
        empty_count = 0
        changed = False
        for line in lines:
            if need_trim:
                stripped = line.strip()
                if stripped != line:
                    changed = True
                line = stripped
            if do_empty:
                if line:
                    empty_count = 0
                    out.append(line)
                elif empty_count < max_empty:
                    empty_count += 1
                    out.append(line)
                else:
                    changed = True
            else:
                out.append(line)
        if not changed:
            return text
        return "\n".join(out)

    def rollback(self, result: RuleChainResult) -> str:
        """回滚 :meth:`apply` 的结果（含内置变换，完全还原为原始输入）。"""
        return result.rollback()

    # ------------------------------------------------------------------
    # 静态变换
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_linebreaks(text: str) -> str:
        """Convert all linebreak variants to Unix-style LF."""
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def normalize_punctuations(self, text: str) -> str:
        """Convert full-width punctuation marks to half-width equivalents."""
        table = self._FULL_WIDTH_TO_HALF_WIDTH
        return _FULLWIDTH_PUNCT_RE.sub(lambda m: table[m.group(0)], text)

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Collapse multiple consecutive spaces/tabs into single spaces."""
        return _WHITESPACE_PATTERN.sub(" ", text)

    @staticmethod
    def trim_whitespace(text: str) -> str:
        """Strip leading and trailing whitespace from each line."""
        return "\n".join(line.strip() for line in text.split("\n"))

    def normalize_empty_lines(self, text: str) -> str:
        """Reduce consecutive empty lines to the configured maximum."""
        lines = text.split("\n")
        result: list[str] = []
        empty_count = 0
        for line in lines:
            if line:
                empty_count = 0
                result.append(line)
            elif empty_count < self.max_consecutive_empty_lines:
                empty_count += 1
                result.append(line)
        return "\n".join(result)

    @staticmethod
    def clean_ssml_xml(text: str) -> str:
        """Remove SSML/XML tags from text, preserving plain content."""
        cleaned = _SSML_XML_PATTERN.sub("", text)
        cleaned = _SELF_CLOSING_TAG_PATTERN.sub("", cleaned)
        return _GENERIC_TAG_PATTERN.sub("", cleaned)

    # ------------------------------------------------------------------
    # 规则链管理
    # ------------------------------------------------------------------

    def add_rule(self, rule: NormalizerRule) -> None:
        self._rule_chain.add(rule)

    def remove_rule(self, name: str) -> bool:
        return self._rule_chain.remove(name)

    @property
    def rule_chain(self) -> RuleChain:
        return self._rule_chain

    # ------------------------------------------------------------------
    # 配置切换
    # ------------------------------------------------------------------

    def set_whitespace_normalization(self, enabled: bool) -> None:
        self.enable_whitespace_normalization = enabled

    def set_linebreak_normalization(self, enabled: bool) -> None:
        self.enable_linebreak_normalization = enabled

    def set_punctuation_normalization(self, enabled: bool) -> None:
        self.enable_punctuation_normalization = enabled

    def set_trim_whitespace(self, enabled: bool) -> None:
        self.enable_trim_whitespace = enabled

    def set_empty_line_normalization(self, enabled: bool, max_lines: int | None = None) -> None:
        self.enable_empty_line_normalization = enabled
        if max_lines is not None:
            self.max_consecutive_empty_lines = max_lines

    def set_ssml_xml_cleaning(self, enabled: bool) -> None:
        self.enable_ssml_xml_cleaning = enabled


__all__ = [
    "TextNormalizer",
    "TextNormalizationConfig",
    "NormalizerRule",
    "RuleChain",
    "RuleChainResult",
    "RuleApplicationRecord",
    "BUILTIN_PRE_RECORD_NAME",
    "NumberRule",
    "DateRule",
    "UnitRule",
    "EnglishAbbrevRule",
    "SpecialSymbolRule",
    "register_rule",
    "register_default_rules",
    "get_rule",
]
