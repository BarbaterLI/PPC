"""切分质量组件：序号解析、标题合理性、结构评分、文本清洗、诊断。

借鉴来源（均为纯规则、零依赖、确定性实现）：

* ``zh-chapter-splitter``（MIT）的「规则融合 + 五维结构评分」与
  「nothing is silently deleted」诊断理念；
* ``noveltoc``（MIT）的目录页剔除与广告行识别思路。

本模块只做纯函数计算，不依赖配置管理器与扩展框架，便于单测与复用。
"""

from __future__ import annotations

import re
import statistics
from typing import Any

from .chapter_types import ChapterInfo

# ---------------------------------------------------------------------------
# 中文数字 / 序号解析
# ---------------------------------------------------------------------------

_CN_DIGITS: dict[str, int] = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS: dict[str, int] = {"十": 10, "百": 100, "千": 1000, "万": 10000}

# 第N章 / 第N回 / 第N节 / 第N卷 / 第N部 / 第N篇 / 第N话
_CN_ORDINAL = re.compile(
    r"^第\s*([0-9零〇一二两三四五六七八九十百千万]+)\s*[章回节卷部篇话集]"
)
_EN_ORDINAL = re.compile(r"^(?:chapter|part|volume|book|section)\s+([0-9]+)", re.IGNORECASE)
_ARABIC_DOT = re.compile(r"^([0-9]{1,4})\s*[.．、]\s*\S")

# 标题标记类型（用于「标记一致性」维度）
_MARKER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("chapter_cn", re.compile(r"^第\s*[0-9零〇一二两三四五六七八九十百千万]+\s*[章回节话集]")),
    ("volume_cn", re.compile(r"^第\s*[0-9零〇一二两三四五六七八九十百千万]+\s*[卷部篇]")),
    ("chapter_en", re.compile(r"^(?:chapter|part|volume|book|section)\s+[0-9]+", re.IGNORECASE)),
    ("arabic_dot", re.compile(r"^[0-9]{1,4}\s*[.．、]\s*\S")),
    ("special", re.compile(r"^(?:序章|序言|楔子|引子|前言|后记|尾声|番外|外传|附录|prologue|epilogue)", re.IGNORECASE)),
]

# 句子化标题的判据：序号前缀后紧跟这些字符时，几乎不可能是章节名
_SENTENCE_PARTICLES = frozenset("的是中里内上下后前让使把被有没就才还也都更最")
_SENTENCE_ENDERS = frozenset("。！？!?…")
# 序号与标题之间的常规分隔符；缺失且紧跟虚词才判为正文句子
_ORDINAL_SEPARATORS = " 　:：-—、.．"


def cn_to_int(text: str) -> int | None:
    """中文数字转整数（支持 十一 / 二十 / 一百零三 / 一千二 等写法）。

    纯阿拉伯数字直接转换。无法解析返回 ``None``。
    """
    text = text.strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    total = 0
    section = 0
    number = 0
    matched = False
    for ch in text:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
            matched = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            matched = True
            if unit == 10000:
                section = (section + number) * unit
                total += section
                section = 0
            else:
                # 「十一」这类以单位开头时，number 为 0 应按 1 计
                section += (number if number else 1) * unit
            number = 0
        else:
            return None
    if not matched:
        return None
    return total + section + number


def extract_ordinal(line: str) -> int | None:
    """从标题行提取序号；无序号返回 ``None``。

    覆盖 ``第N章`` / ``Chapter N`` / ``N.`` 三类常见写法。
    """
    stripped = line.strip()
    if not stripped:
        return None
    match = _CN_ORDINAL.match(stripped)
    if match:
        return cn_to_int(match.group(1))
    match = _EN_ORDINAL.match(stripped)
    if match:
        return int(match.group(1))
    match = _ARABIC_DOT.match(stripped)
    if match:
        return int(match.group(1))
    return None


def marker_kind(line: str) -> str:
    """返回标题的标记类型（用于标记一致性评估）。"""
    stripped = line.strip()
    for name, pattern in _MARKER_PATTERNS:
        if pattern.match(stripped):
            return name
    return "other"


# ---------------------------------------------------------------------------
# 标题合理性
# ---------------------------------------------------------------------------


def title_plausible(line: str, max_length: int = 40) -> bool:
    """判断一行是否**可能**是章节标题（用于压制正文误触发）。

    判据（任一命中即判定为正文句子）：

    1. 长度超过 ``max_length``——章节标题通常很短；
    2. 以句号「。」结尾——章节标题几乎不这样收尾；
    3. 序号后**紧贴**虚词（无空格/冒号等分隔）且整行较长，典型如
       「第10章的内容他记不太清了」。

    注意：真实网文标题常以「！」「？」「……」结尾、含逗号、或以「你/我/他/
    最/更」等字开头（如「第0022章 老师也是魂师？」「第1971章 你们都是我的
    假伙伴吧……」），这些**不得**被误杀——实测某书 1983 个真实标题全部保留。
    """
    stripped = line.strip()
    if not stripped:
        return False
    if len(stripped) > max_length:
        return False
    if stripped[-1] == "。":
        return False

    for pattern in (_CN_ORDINAL, _EN_ORDINAL, _ARABIC_DOT):
        match = pattern.match(stripped)
        if not match:
            continue
        tail = stripped[match.end():]
        if tail and tail[0] not in _ORDINAL_SEPARATORS:
            remainder = tail.lstrip(_ORDINAL_SEPARATORS)
            if remainder and remainder[0] in _SENTENCE_PARTICLES and len(stripped) > 10:
                return False
        break
    return True


# ---------------------------------------------------------------------------
# 五维结构评分
# ---------------------------------------------------------------------------

_SCORE_WEIGHTS = {
    "continuity": 0.30,
    "uniformity": 0.20,
    "count": 0.15,
    "marker": 0.15,
    "coverage": 0.20,
}


def _continuity_ratio(ordinals: list[int]) -> float:
    """序号连续性：相邻两章的序号是否 +1（允许卷内重置为 1）。"""
    pairs = 0
    good = 0
    for prev, cur in zip(ordinals, ordinals[1:], strict=False):
        pairs += 1
        if cur == prev + 1 or (cur == 1 and prev > 1):
            good += 1
    if pairs == 0:
        # 没有可比较的相邻对：单章或无序号 → 中性，不给满分也不给零分
        return 0.5
    return good / pairs


def _uniformity(lengths: list[int]) -> float:
    """长度均匀性：章节长度中位数附近的比例（对极端长短更稳健）。"""
    clean = [n for n in lengths if n > 0]
    if len(clean) < 2:
        return 0.5
    median = statistics.median(clean)
    if median <= 0:
        return 0.0
    within = sum(1 for n in clean if median * 0.25 <= n <= median * 4)
    return within / len(clean)


def _count_sanity(chapter_count: int) -> float:
    """数量合理性：1 章（等于没切）与 0 章得低分。"""
    if chapter_count <= 0:
        return 0.0
    if chapter_count == 1:
        return 0.15
    if chapter_count <= 3:
        return 0.7
    return 1.0


def _marker_consistency(kinds: list[str]) -> float:
    """标记一致性：同一套标记类型覆盖的比例（混用多种格式通常意味着误判）。"""
    meaningful = [k for k in kinds if k != "other"]
    if not meaningful:
        return 0.3
    dominant = max(set(meaningful), key=meaningful.count)
    return meaningful.count(dominant) / len(kinds)


def _coverage(chapters: list[ChapterInfo], total_chars: int) -> float:
    """覆盖率：章节正文总字数占全文的比例（防「切出几章、丢掉大半本」）。"""
    if total_chars <= 0:
        return 0.0
    covered = sum(len(c.content) for c in chapters)
    return min(1.0, covered / total_chars)


def structural_score(chapters: list[ChapterInfo], content: str) -> tuple[float, dict[str, float]]:
    """对一次切分结果做五维结构评分，返回 ``(总分, 各维度明细)``。

    维度与权重：序号连续性 0.30 / 长度均匀性 0.20 / 数量合理性 0.15 /
    标记一致性 0.15 / 覆盖率 0.20。分数区间 ``[0, 1]``。
    """
    ordinals = [o for o in (extract_ordinal(c.title) for c in chapters) if o is not None]
    lengths = [len(c.content) for c in chapters]
    kinds = [marker_kind(c.title) for c in chapters]

    detail = {
        "continuity": _continuity_ratio(ordinals),
        "uniformity": _uniformity(lengths),
        "count": _count_sanity(len(chapters)),
        "marker": _marker_consistency(kinds),
        "coverage": _coverage(chapters, len(content)),
    }
    total = sum(detail[key] * weight for key, weight in _SCORE_WEIGHTS.items())
    return round(total, 4), detail


# ---------------------------------------------------------------------------
# 文本清洗：目录块 / 广告行 / 乱码行
# ---------------------------------------------------------------------------

_TOC_MARKER = re.compile(
    r"^(?:目\s*录|目\s*次|contents|table of contents)\s*[:：]?$", re.IGNORECASE
)
_AD_KEYWORDS = re.compile(
    r"(最新章节|全文阅读|无弹窗|请勿转载|首发|笔趣阁|小说网|加群|福利群|"
    r"关注公众号|求收藏|求月票|求推荐票|手机阅读|免费阅读|最新网址|请收藏)"
)
_URL_PATTERN = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
# 目录页 / 广告行长度上限：超过则更可能是正文
_AD_MAX_LENGTH = 120
_TOC_MAX_LENGTH = 60


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > _TOC_MAX_LENGTH:
        return False
    return extract_ordinal(stripped) is not None or marker_kind(stripped) == "special"


def find_toc_lines(lines: list[str]) -> set[int]:
    """找出目录页所在行号集合（0-based）。

    两类识别：

    1. **显式标记**：出现「目录/目次/Contents」行后，紧随的连续标题行块；
    2. **隐式连续**：开头附近出现 ≥8 行连续（中间无空行）的短标题行，
       且其后紧跟大段正文——这种情况几乎只可能是目录。

    **边界判定（关键）**：目录里的序号是严格递增的（1,2,3,…N）；正文开始后
    序号会「回绕」（重新从 1 起）或变为非数字。因此扫描遇到「序号未严格增大」
    的标题行即视为目录结束——否则会把正文第一章的标题一并剔除，导致该章
    正文变成孤儿并并入下一章（实测会少 1 章）。

    识别后由调用方决定是否剔除；剔除会让行号基于清洗后的文本重算。
    """
    result: set[int] = set()
    total = len(lines)
    if total < 3:
        return result

    def _ordinal(value: str) -> int | None:
        return extract_ordinal(value.strip())

    # 1. 显式「目录」标记
    for i, line in enumerate(lines):
        if _TOC_MARKER.match(line.strip()):
            result.add(i)
            j = i + 1
            seen = 0
            last_ord: int | None = None
            while j < total:
                stripped = lines[j].strip()
                if not stripped:
                    j += 1
                    continue
                if not _looks_like_heading(stripped):
                    break
                ord_value = _ordinal(stripped)
                # 序号必须严格递增；回绕/非数字即为目录结束（正文开始）
                if ord_value is not None and last_ord is not None and ord_value <= last_ord:
                    break
                if ord_value is None and seen > 0:
                    break
                result.add(j)
                seen += 1
                last_ord = ord_value if ord_value is not None else last_ord
                j += 1
            if seen == 0:
                # 只有「目录」二字、后面不是标题列表 → 不当作目录处理
                result.discard(i)
            break

    if result:
        return result

    # 2. 隐式：开头 15% 范围内 ≥8 行连续短标题（无空行间隔且序号递增）
    scan_limit = max(1, min(total, int(total * 0.15) or 1))
    run_start = -1
    run_len = 0
    run_last_ord: int | None = None
    best: tuple[int, int] = (-1, 0)
    for i in range(scan_limit):
        ord_value = _ordinal(lines[i]) if _looks_like_heading(lines[i]) else None
        continues = _looks_like_heading(lines[i]) and (
            run_len == 0 or (ord_value is not None and run_last_ord is not None and ord_value > run_last_ord)
        )
        if continues:
            if run_len == 0:
                run_start = i
            run_len += 1
            run_last_ord = ord_value if ord_value is not None else run_last_ord
        else:
            if run_len > best[1]:
                best = (run_start, run_len)
            run_len = 0
            run_last_ord = ord_value if _looks_like_heading(lines[i]) else None
            if _looks_like_heading(lines[i]):
                run_start = i
                run_len = 1
    if run_len > best[1]:
        best = (run_start, run_len)
    if best[1] >= 8:
        result.update(range(best[0], best[0] + best[1]))
    return result


def is_ad_line(line: str) -> bool:
    """整行广告 / 站点水印判定（保守：宁漏删不误删正文）。

    命中任一条件视为广告：

    1. 含站点水印关键词（最新章节 / 请勿转载 / 加群 / 求月票……）且行较短；
    2. 几乎只有网址（去掉网址后剩余 ≤4 字符，如「www.xxx.com」）——
       正文叙述里夹网址（如「他打开了www.xxx.com这个网站」）不命中。
    """
    stripped = line.strip()
    if not stripped or len(stripped) > _AD_MAX_LENGTH:
        return False
    if _AD_KEYWORDS.search(stripped):
        return True
    match = _URL_PATTERN.search(stripped)
    if not match or len(stripped) > 60:
        return False
    remainder = _URL_PATTERN.sub("", stripped).strip(" 　:：|｜-—·.")
    return len(remainder) <= 4


def is_mojibake_line(line: str) -> bool:
    """乱码行判定：替换字符 / 控制字符占比过高。"""
    stripped = line.strip()
    if len(stripped) < 4:
        return False
    bad = sum(1 for ch in stripped if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\t"))
    return bad / len(stripped) > 0.3


def clean_text(
    lines: list[str],
    *,
    strip_ads: bool = True,
    drop_toc: bool = True,
) -> tuple[list[str], dict[str, int]]:
    """清洗文本行，返回 ``(保留行, 统计)``。

    统计包含 ``toc_removed`` / ``ad_removed`` / ``mojibake_removed``，
    让「删了什么」始终可审查——对应 zh-chapter-splitter 的
    「nothing is silently deleted」原则。
    """
    stats = {"toc_removed": 0, "ad_removed": 0, "mojibake_removed": 0}
    if not lines:
        return lines, stats

    toc_lines = find_toc_lines(lines) if drop_toc else set()
    stats["toc_removed"] = len(toc_lines)

    kept: list[str] = []
    for i, line in enumerate(lines):
        if i in toc_lines:
            continue
        if is_mojibake_line(line):
            stats["mojibake_removed"] += 1
            continue
        # 不误删标题行：广告判定与标题判定冲突时保留
        if strip_ads and is_ad_line(line) and not _looks_like_heading(line):
            stats["ad_removed"] += 1
            continue
        kept.append(line)
    return kept, stats


# ---------------------------------------------------------------------------
# 诊断报告
# ---------------------------------------------------------------------------


def diagnose(
    chapters: list[ChapterInfo],
    content: str,
    *,
    dropped: list[dict[str, Any]] | None = None,
    clean_stats: dict[str, int] | None = None,
    preset: str = "",
) -> dict[str, Any]:
    """生成切分诊断报告（人类可审查，不静默）。

    字段含义：

    * ``confidence``：五维结构评分总分，0..1；
    * ``problem_label``：``ok`` / ``no_heading_match`` / ``too_few_chapters`` /
      ``low_coverage`` / ``ordinal_gaps``；
    * ``ordinal_gaps``：序号断档明细（真实章节也可能是跳号，仅供复核）；
    * ``dropped_chapters``：因长度被丢弃的章节（不再只写日志）；
    * ``cleaning``：清洗统计。
    """
    score, detail = structural_score(chapters, content)
    ordinals = [(c.index, extract_ordinal(c.title)) for c in chapters]
    numbered = [(idx, o) for idx, o in ordinals if o is not None]

    gaps: list[dict[str, Any]] = []
    for (prev_i, prev_o), (cur_i, cur_o) in zip(numbered, numbered[1:], strict=False):
        if cur_o != prev_o + 1 and not (cur_o == 1 and prev_o > 1):
            gaps.append({"after_index": prev_i, "from": prev_o, "to": cur_o, "index": cur_i})

    dropped_list = dropped or []
    if not chapters:
        label = "no_heading_match"
    elif len(chapters) == 1:
        label = "too_few_chapters"
    elif detail["coverage"] < 0.8:
        label = "low_coverage"
    elif gaps:
        label = "ordinal_gaps"
    else:
        label = "ok"

    return {
        "preset": preset,
        "confidence": score,
        "problem_label": label,
        "dimensions": {k: round(v, 4) for k, v in detail.items()},
        "chapter_count": len(chapters),
        "ordinal_gaps": gaps,
        "dropped_chapters": dropped_list,
        "cleaning": clean_stats or {},
    }


__all__ = [
    "clean_text",
    "cn_to_int",
    "diagnose",
    "extract_ordinal",
    "find_toc_lines",
    "is_ad_line",
    "is_mojibake_line",
    "marker_kind",
    "structural_score",
    "title_plausible",
]
