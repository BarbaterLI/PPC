"""Chapter Splitter - 章节切分单一实现。

扁平分割与卷章两级分割的唯一算法实现，``SplitterExecutor``（split profile +
自定义规则）与 ``ChapterEngine``（engine profile + 标题标准化钩子）共用，
仅通过构造参数区分消费方差异。
"""

import logging
import re
from collections.abc import Callable
from typing import Any

from ..config import PPCConfig
from ..config.schema import RuleType
from ..utils.core import sanitize_filename
from ..utils.files import strip_bom
from .chapter_types import ChapterInfo, VolumeInfo
from .split_quality import clean_text, diagnose, extract_ordinal, structural_score, title_plausible
from .splitter_strategies import PatternRegistry, RuleMatcher

logger = logging.getLogger(__name__)


class ChapterSplitter:
    """章节切分引擎：扁平 / 卷章两级。"""

    def __init__(
        self,
        config: PPCConfig,
        *,
        registry: PatternRegistry,
        custom_rules: list | None = None,
        title_normalizer: Callable[[str], str] | None = None,
        enable_cleaning: bool = True,
        enable_plausibility: bool = True,
    ):
        self.config = config
        self.registry = registry
        self.custom_rules = custom_rules or []
        self.title_normalizer = title_normalizer
        self.matcher = RuleMatcher(config, registry, self.custom_rules, title_normalizer)
        self._current_volumes: list[VolumeInfo] | None = None
        # 文本清洗（目录块 / 广告行 / 乱码行）与标题合理性校验：
        # ChapterEngine（EPUB 分章）显式关闭清洗，保持其既有行为逐字节不变。
        self.enable_cleaning = enable_cleaning
        self.enable_plausibility = enable_plausibility
        # 最近一次切分的诊断报告（参照 zh-chapter-splitter 的「不静默」理念）
        self.last_report: dict[str, Any] | None = None
        self._dropped: list[dict[str, Any]] = []

    def split_content(self, content: str, hierarchical: bool | None = None) -> list[ChapterInfo]:
        """分割内容

        ``hierarchical`` 为 ``None`` 时从 ``config.split.hierarchical_split`` 读取，
        保持向后兼容；显式传入时直接使用该值，避免调用方临时修改共享配置
        （既保证异常安全，也避免多线程下的相互干扰）。

        进入前统一剥离开头的 BOM：``str.strip()`` **不**去除 ``U+FEFF``，
        若首行形如 ``\\ufeff第一章…`` 则章首正则失配 → 首章被并入下一章，
        且该字符会随正文进入 TTS。此处为防御层，根因已在
        :func:`src.utils.files.read_text_auto` 修复。

        随后执行 :meth:`_split_inline_headings`：若自定义规则声明了
        ``search_in_line``，先按该规则把「标题粘在上一行末尾」的行拆开，
        再走常规的行首切分（扁平 / 卷章两级）。
        """
        content = strip_bom(content)
        content = self._split_inline_headings(content)

        if hierarchical is None:
            hierarchical = self.config.split.hierarchical_split

        # 清洗（目录块 / 广告行 / 乱码行）。清洗统计进诊断报告，
        # 保证「删了什么」可审查，而不是悄悄丢掉。
        clean_stats: dict[str, int] = {}
        if self.enable_cleaning:
            content, clean_stats = self._clean(content)

        self._dropped = []
        preset = str(getattr(self.config.split, "preset", "") or "")
        if preset == "auto":
            chapters, used_preset = self._split_auto(content, hierarchical)
        else:
            used_preset = preset
            chapters = (
                self._split_hierarchical(content) if hierarchical else self._split_flat(content, hierarchical=False)
            )

        self.last_report = diagnose(
            chapters,
            content,
            dropped=self._dropped,
            clean_stats=clean_stats,
            preset=used_preset,
        )
        return chapters

    def _clean(self, content: str) -> tuple[str, dict[str, int]]:
        """按配置清洗文本行，返回 ``(清洗后内容, 统计)``。"""
        split_config = self.config.split
        lines = content.splitlines(keepends=True)
        kept, stats = clean_text(
            lines,
            strip_ads=bool(getattr(split_config, "strip_ads", True)),
            drop_toc=bool(getattr(split_config, "drop_toc_block", True)),
        )
        if not any(stats.values()):
            return content, stats
        logger.info(
            "切分前清洗: 目录 %d 行 / 广告 %d 行 / 乱码 %d 行",
            stats["toc_removed"],
            stats["ad_removed"],
            stats["mojibake_removed"],
        )
        return "".join(kept), stats

    def _candidate_presets(self, content: str) -> list[str]:
        """``preset=auto`` 时的候选预设：内置预设 + 按文本字符集补充。"""
        available = set(self.registry.list_names())
        candidates = [p for p in ("chinese_novel", "english_novel", "default") if p in available]
        if "japanese_novel" in available and re.search(r"[\u3040-\u30ff]", content):
            candidates.append("japanese_novel")
        if "korean_novel" in available and re.search(r"[\uac00-\ud7af]", content):
            candidates.append("korean_novel")
        return candidates or ["default"]

    def _split_auto(self, content: str, hierarchical: bool) -> tuple[list[ChapterInfo], str]:
        """多预设竞争：每套预设各切一遍，用五维结构评分选最优。

        借鉴 ``zh-chapter-splitter`` 的「规则融合」：单套规则命中率低时不再
        直接回退「全文」，而是让多套规则竞争，用结构指标仲裁。

        评分相同时优先靠前的预设（chinese_novel → english_novel → default），
        保证结果确定、可复现。
        """
        best: list[ChapterInfo] | None = None
        best_preset = ""
        best_score = -1.0
        best_detail: dict[str, float] = {}
        effective_hierarchical = hierarchical
        for preset in self._candidate_presets(content):
            try:
                chapters = (
                    self._split_hierarchical(content, preset=preset)
                    if effective_hierarchical
                    else self._split_flat(content, hierarchical=False, preset=preset)
                )
            except Exception as exc:  # noqa: BLE001 - 单套预设失败不影响其余
                logger.debug("预设 %s 切分失败: %s", preset, exc)
                continue
            score, detail = structural_score(chapters, content)
            if score > best_score:
                best, best_preset, best_score, best_detail = chapters, preset, score, detail
        if best is None:
            logger.warning("所有预设均失败，回退 default 预设")
            fallback = "default" if "default" in self.registry.list_names() else ""
            best = self._split_flat(content, hierarchical=False, preset=fallback)
            best_preset = "default"
        else:
            logger.info(
                "预设竞争选中 %s（评分 %.3f：%s）",
                best_preset,
                best_score,
                ", ".join(f"{k}={v:.2f}" for k, v in best_detail.items()),
            )
        return best, best_preset

    # ------------------------------------------------------------------
    # 行内标题（排版错误修复）
    # ------------------------------------------------------------------

    def _inline_rule_patterns(self) -> list[tuple[Any, re.Pattern[str], list[re.Pattern[str]]]]:
        """收集启用了 ``search_in_line`` 的正则规则（含预编译的排除模式）。"""
        compiled: list[tuple[Any, re.Pattern[str], list[re.Pattern[str]]]] = []
        for rule in self.custom_rules:
            if not (rule.enabled and rule.search_in_line):
                continue
            if rule.rule_type != RuleType.REGEX:
                logger.warning("规则 '%s' 的 search_in_line 仅支持 regex 类型，已忽略", rule.name)
                continue
            compiled.append(
                (
                    rule,
                    re.compile(rule.pattern, re.IGNORECASE),
                    [re.compile(p, re.IGNORECASE) for p in rule.excluded_patterns],
                )
            )
        return compiled

    def _split_inline_headings(self, content: str) -> str:
        """把「章节标题粘在上一行末尾」的行就地拆成独立标题行。

        典型排版错误（标题前无换行、标题后紧跟标题文字）::

            　　他们也不用逃了，直接躺平……等死是第5章刺舌人之城清点空间物资

        命中点之前的文本仍属上一章，命中点之后的文本单独成行，后续的
        行首匹配逻辑（``RuleMatcher.match_line``）即可正常识别。命中点前
        只有缩进/空白时不拆（本来就是一整行标题，常规匹配已能命中）。
        """
        compiled = self._inline_rule_patterns()
        if not compiled:
            return content

        out: list[str] = []
        changed = False
        for line in content.splitlines(keepends=True):
            body = line.rstrip("\r\n")
            ending = line[len(body) :]
            cut = self._first_inline_cut(body, compiled)
            if cut is None:
                out.append(line)
                continue
            changed = True
            out.append(body[:cut].rstrip() + (ending or "\n"))
            out.append(body[cut:] + ending)

        return "".join(out) if changed else content

    @staticmethod
    def _first_inline_cut(
        text: str, compiled: list[tuple[Any, re.Pattern[str], list[re.Pattern[str]]]]
    ) -> int | None:
        """返回该行最靠前的可拆分位置（光标），无需拆分时返回 ``None``。"""
        if not text.strip():
            return None

        best: int | None = None
        for _rule, pattern, excluded in compiled:
            if any(p.search(text) for p in excluded):
                continue
            match = pattern.search(text)
            if match is None:
                continue
            cut = match.start()
            if not text[:cut].strip():
                continue
            if best is None or cut < best:
                best = cut
        return best

    def _split_hierarchical(self, content: str, preset: str | None = None) -> list[ChapterInfo]:
        """卷章两级分割"""
        lines = content.splitlines(keepends=True)

        volumes = self._detect_volumes(content)

        if not volumes:
            return self._split_flat(content, preset=preset)

        for volume in volumes:
            self._split_volume(volume, lines)

        all_chapters = []
        global_index = 0
        for volume in volumes:
            for chapter in volume.chapters or []:
                global_index += 1
                chapter.index = global_index
                chapter._volume_index = volume.index
                chapter._volume_title = volume.title
                all_chapters.append(chapter)

        self._current_volumes = volumes

        return all_chapters

    def _split_flat(self, content: str, hierarchical: bool | None = None, preset: str | None = None) -> list[ChapterInfo]:
        """扁平分割

        ``hierarchical`` 为 ``None`` 时从 ``config.split.hierarchical_split`` 读取，
        保持向后兼容；显式传入时直接使用该值，避免调用方临时修改共享配置。

        ``preset`` 显式传入时覆盖 ``config.split.preset``（用于 ``auto`` 模式下
        多预设竞争）；未传入时沿用配置。
        """
        lines = content.splitlines(keepends=True)
        split_config = self.config.split
        if hierarchical is None:
            hierarchical = split_config.hierarchical_split

        effective_preset = preset if preset is not None else split_config.preset

        # 预先计算排序后的规则与合并后的模式，避免在每行匹配时重复排序/合并
        sorted_rules = self.matcher.rules_by_priority()
        merged_patterns = self.matcher.merged_patterns(effective_preset)

        chapters = []
        current_chapter: ChapterInfo | None = None
        chapter_index = 0
        skip_until_index = 0

        for i, line in enumerate(lines):
            if i < skip_until_index:
                continue

            stripped = line.strip()

            if not stripped:
                continue

            # 在层级模式下跳过卷标记行
            if hierarchical and self.matcher.is_volume_line(line):
                continue

            match_found, matched_rule = self.matcher.match_line(
                line, i, lines, sorted_rules=sorted_rules, merged_patterns=merged_patterns
            )

            # 内置模式命中后追加「标题合理性」校验：内置正则用 ``(.*)$`` 贪婪
            # 匹配到行尾，所以正文里「第10章的内容他记不太清了……」这种句子
            # 也会命中。自定义规则有自己的 validate_title，不受此约束。
            if (
                match_found
                and matched_rule is None
                and self.enable_plausibility
                and not title_plausible(line, int(getattr(split_config, "heading_max_length", 40) or 40))
            ):
                match_found = False

            if match_found:
                if matched_rule and matched_rule.merge_to_previous:
                    continue

                if current_chapter:
                    current_chapter.end_line = i
                    finalized = self._finalize_chapter(current_chapter, lines, split_config.min_chapter_length)
                    if finalized:
                        chapters.append(finalized)

                if matched_rule and not self.matcher.validate_title(line, matched_rule):
                    continue

                chapter_index += 1
                extracted_title = self._extract_chapter_title(stripped, matched_rule)
                # 首章之前若有非空白、未匹配任何章节模式的前导内容（序言/简介），
                # 令首章 start_line=0 把它并入首章：否则这些行不进入任何章节、
                # 在"有章节"时被静默丢弃（与末尾"无章节则保留全文"的 fallback 意图矛盾）。
                # 规则显式要求 drop_preamble 时不并入（小说 txt 的文案/简介/广告区）。
                start_line = i
                drop_preamble = bool(matched_rule and matched_rule.drop_preamble)
                if chapter_index == 1 and i > 0 and not drop_preamble and "".join(lines[:i]).strip():
                    start_line = 0
                current_chapter = ChapterInfo(
                    index=chapter_index, title=extracted_title, start_line=start_line, end_line=len(lines), content=""
                )

                if matched_rule and matched_rule.stop_on_match:
                    break

                skip_lines = max(matched_rule.skip_lines_after_match, matched_rule.consume_lines - 1) if matched_rule else 0
                skip_until_index = i + 1 + skip_lines

        if current_chapter:
            finalized = self._finalize_chapter(current_chapter, lines, split_config.min_chapter_length)
            if finalized or not chapters:
                chapters.append(finalized if finalized else current_chapter)

        if not chapters and lines:
            fallback_title = self.title_normalizer("全文") if self.title_normalizer else "全文"
            chapters.append(
                ChapterInfo(index=1, title=fallback_title, start_line=0, end_line=len(lines), content="".join(lines).strip())
            )

        return chapters

    def _split_volume(self, volume: VolumeInfo, lines: list[str]) -> VolumeInfo:
        """在单个卷范围内识别章

        通过 ``hierarchical=False`` 参数显式禁用层级分割，而非临时修改共享配置，
        既保证异常安全（异常不会留下被篡改的配置），也避免多线程下的相互干扰。
        """
        volume_lines = lines[volume.start_line : volume.end_line]
        volume_content = "".join(volume_lines)

        chapters = self._split_flat(volume_content, hierarchical=False)

        for chapter in chapters:
            chapter.start_line += volume.start_line
            chapter.end_line = min(chapter.end_line + volume.start_line, volume.end_line)

        volume.chapters = chapters

        return volume

    def _detect_volumes(self, content: str) -> list[VolumeInfo]:
        """扫描全文识别卷标记"""
        lines = content.splitlines(keepends=True)
        preset = self.config.split.preset
        volume_patterns = self.registry.get_volume(preset)

        volume_rules = [r for r in self.custom_rules if r.enabled and r.is_volume_rule]

        volumes = []
        current_volume: VolumeInfo | None = None
        volume_index = 0

        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue

            is_volume_match = False
            volume_title = stripped

            for pattern in volume_patterns:
                if pattern.match(stripped):
                    is_volume_match = True
                    break

            if not is_volume_match and volume_rules:
                for rule in volume_rules:
                    if self.matcher.check_rule_match(line, i, lines, rule):
                        is_volume_match = True
                        if rule.volume_dir_format:
                            volume_title = self._format_volume_name(rule, stripped, volume_index + 1)
                        break

            if is_volume_match:
                if current_volume:
                    current_volume.end_line = i
                    volumes.append(current_volume)

                volume_index += 1
                safe_title = sanitize_filename(volume_title, max_length=self.config.split.max_filename_length) or f"volume_{volume_index:02d}"
                current_volume = VolumeInfo(
                    index=volume_index, title=safe_title, start_line=i, end_line=len(lines), chapters=[]
                )

        if current_volume:
            volumes.append(current_volume)

        return volumes

    def _format_volume_name(self, rule, title: str, index: int) -> str:
        """格式化卷目录名"""
        fmt = rule.volume_dir_format or "{title}"
        return fmt.format(title=title, index=index)

    def _finalize_chapter(self, chapter: ChapterInfo, lines: list[str], min_length: int) -> ChapterInfo | None:
        """完成当前章节，检查长度后返回。

        **短章豁免**：带明确序号的章节（``第N章`` / ``Chapter N`` / ``N.``）即使
        正文短于 ``min_length`` 也保留。原实现一律按长度丢弃，实测会把真实存在
        的短章（对话密集章、番外、后记常见几十字）静默删掉——例如 15 章样本里
        丢了第 5/10/15 章。序号本身就证明它是真章节，长度不该作为否决依据。

        空正文的章节仍丢弃（目录页条目正是这种形态），并记入 ``_dropped``
        供诊断报告审查——**不静默删除**。

        可用 ``split.keep_short_numbered_chapters=false`` 关闭该豁免。
        """
        chapter.content = "".join(lines[chapter.start_line : chapter.end_line]).strip()

        if len(chapter.content) >= min_length:
            return chapter

        keep_short = bool(getattr(self.config.split, "keep_short_numbered_chapters", True))
        has_ordinal = extract_ordinal(chapter.title) is not None
        if keep_short and has_ordinal and chapter.content:
            logger.info(
                "章节 '%s' 正文仅 %d 字（< %d），因带序号而保留", chapter.title, len(chapter.content), min_length
            )
            return chapter

        if chapter.content:
            logger.warning(
                "章节 '%s' 内容长度 %d 小于最小长度 %d，将被丢弃", chapter.title, len(chapter.content), min_length
            )
            self._dropped.append(
                {"title": chapter.title, "length": len(chapter.content), "reason": "too_short"}
            )
        return None

    def _extract_chapter_title(self, stripped: str, matched_rule: Any | None) -> str:
        """计算章节标题：engine profile 使用标准化文本，split profile 按规则提取。"""
        if self.title_normalizer:
            return self.title_normalizer(stripped)
        return self.matcher.extract_title(stripped, matched_rule)

    def get_volume_stats(self) -> list[dict[str, Any]]:
        """获取卷统计信息"""
        if not self._current_volumes:
            return []

        stats = []
        for vol in self._current_volumes:
            stats.append(
                {
                    "index": vol.index,
                    "title": vol.title,
                    "chapter_count": len(vol.chapters or []),
                }
            )
        return stats


__all__ = [
    "ChapterSplitter",
]
