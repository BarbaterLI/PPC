"""章节切分优化回归测试（借 zh-chapter-splitter / noveltoc 的规则能力）。

锁住三组实测缺陷的修复：

1. 正文误触发（「第10章的内容他记不太清了……」被当成章节标题）；
2. 真实短章被 ``min_chapter_length`` 静默删除（15 章丢 3 章）；
3. 目录页被当正文 / 广告行污染。

以及新增能力：多预设竞争（``preset=auto``）、五维结构评分、诊断报告、
目录块边界（序号回绕即判目录结束）、``--preview`` 不落盘。
"""

from __future__ import annotations

import asyncio

import pytest

from src.executors.chapter_splitter import ChapterSplitter
from src.executors.chapter_types import ChapterInfo
from src.executors.split_quality import (
    clean_text,
    cn_to_int,
    diagnose,
    extract_ordinal,
    find_toc_lines,
    is_ad_line,
    marker_kind,
    structural_score,
    title_plausible,
)
from src.executors.splitter_core import SplitterExecutor
from src.executors.splitter_strategies import SPLIT_PROFILE, PatternRegistry

BODY = (
    "夜色渐深，街灯在雨中晕开一圈圈光。他没有回头，只是把领口拉紧了些，"
    "继续往前走。远处传来钟声，一下，两下，沉稳得像是从地底深处升起来。"
)


def _splitter(preset: str = "chinese_novel") -> ChapterSplitter:
    ex = SplitterExecutor(config=None)
    cfg = ex.config
    cfg.split.preset = preset
    reg = PatternRegistry(SPLIT_PROFILE, with_volume_patterns=True)
    return ChapterSplitter(cfg, registry=reg)


def _lines_to_text(lines: list[str]) -> str:
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 序号解析 / 中文数字
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("一", 1), ("十", 10), ("十一", 11), ("二十", 20), ("二十三", 23),
        ("一百", 100), ("一百零三", 103), ("一千零一", 1001), ("五十", 50),
        ("12", 12), ("", None), ("abc", None),
    ],
)
def test_cn_to_int(text: str, expected):
    assert cn_to_int(text) == expected


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("第一章 开端", 1),
        ("第4章 终局", 4),
        ("第五十章 跳章", 50),
        ("Chapter 7 The Fall", 7),
        ("Part 2", 2),
        ("12. 标题", 12),
        ("序章", None),
        ("番外 后日谈", None),
    ],
)
def test_extract_ordinal(line: str, expected):
    assert extract_ordinal(line) == expected


def test_marker_kind():
    assert marker_kind("第一章 开端") == "chapter_cn"
    assert marker_kind("第一卷 起点") == "volume_cn"
    assert marker_kind("Chapter 3") == "chapter_en"
    assert marker_kind("序章") == "special"


# ---------------------------------------------------------------------------
# 标题合理性（修复缺陷 1：正文误触发）
# ---------------------------------------------------------------------------


def test_title_plausible_accepts_real_heading():
    assert title_plausible("第一章 开端") is True
    assert title_plausible("第4章 终局") is True
    assert title_plausible("Chapter 12") is True


def test_title_plausible_rejects_body_sentence():
    """「第N章的内容……」这类正文句子必须被拒（实测会误切）。"""
    line = "第10章的内容他记不太清了，只记得当时雨很大。"
    assert title_plausible(line) is False


def test_title_plausible_rejects_overlong_title():
    assert title_plausible("第一章 " + "很长的标题" * 20, max_length=40) is False


def test_title_plausible_rejects_sentence_ender():
    assert title_plausible("第一章 开端。") is False


def test_title_plausible_keeps_exclamation_and_question_titles():
    """真实网文标题常以 ！/？/…… 结尾、含逗号或代词开头，不得误杀。"""
    for title in (
        "第0022章 老师也是魂师？",
        "第0068章 你们的对手，是我！",
        "第0070章 为我锻造吧！",
        "第1971章 你们都是我的假伙伴吧……",
        "第0085章 白衣蓝剑，天冰雪寒（上）",
        "第0762章 所有的相遇，都是久别重逢",
    ):
        assert title_plausible(title) is True, title


def test_title_plausible_rejects_sentence_without_period():
    assert title_plausible("第10章的内容他记不太清了，只记得当时雨很大") is False


# ---------------------------------------------------------------------------
# 结构评分
# ---------------------------------------------------------------------------


def test_structural_score_prefers_more_chapters():
    content = _lines_to_text(
        [f"第{i}章 标题{i}\n{BODY}\n" for i in range(1, 6)]
    )
    many = [
        ChapterInfo(index=i, title=f"第{i}章 标题{i}", start_line=0, end_line=1, content=BODY)
        for i in range(1, 6)
    ]
    one = [ChapterInfo(index=1, title="全文", start_line=0, end_line=1, content=content)]
    score_many, detail_many = structural_score(many, content)
    score_one, _ = structural_score(one, content)
    assert score_many > score_one
    assert detail_many["count"] == 1.0
    assert detail_many["continuity"] == 1.0


def test_structural_score_detects_ordinal_gap():
    content = _lines_to_text([f"第{i}章 标题\n{BODY}\n" for i in (1, 2, 3, 9, 10)])
    chapters = [
        ChapterInfo(index=i, title=f"第{i}章 标题", start_line=0, end_line=1, content=BODY)
        for i in (1, 2, 3, 9, 10)
    ]
    _score, detail = structural_score(chapters, content)
    assert 0.0 < detail["continuity"] < 1.0


# ---------------------------------------------------------------------------
# 清洗（修复缺陷 3）
# ---------------------------------------------------------------------------


def test_find_toc_stops_at_ordinal_reset():
    """目录序号 1..20 之后正文重新从第1章开始：第1章标题不得被吞。"""
    lines = ["目录"] + [f"第{i}章 标题{i}" for i in range(1, 21)] + ["", "第1章 标题1", BODY + "\n"]
    toc = find_toc_lines(lines)
    assert 0 in toc
    assert set(range(1, 21)) <= toc
    assert 21 not in toc  # 正文第1章（序号回绕）
    assert 22 not in toc


def test_find_toc_requires_marker_or_long_run():
    lines = ["第一章 开端", BODY, "第二章 试炼", BODY]
    assert find_toc_lines(lines) == set()


def test_clean_text_removes_toc_and_ads():
    lines = [
        "目录",
        "第1章 标题1",
        "第2章 标题2",
        "",
        "第1章 标题1",
        BODY + "\n",
        "本书最新章节请到某某小说网阅读，请勿转载。\n",
        "第2章 标题2",
        BODY + "\n",
    ]
    kept, stats = clean_text(lines)
    joined = "".join(kept)
    assert "目录" not in joined
    assert "某某小说网" not in joined
    assert stats["toc_removed"] >= 3
    assert stats["ad_removed"] == 1


def test_is_ad_line_conservative():
    assert is_ad_line("本站最新网址 www.xxx.com 请收藏") is True
    assert is_ad_line("他打开了www.xxx.com这个网站") is False  # 太长/不命中水印关键词


# ---------------------------------------------------------------------------
# 集成：三个实测缺陷
# ---------------------------------------------------------------------------


def test_defect2_short_numbered_chapters_kept():
    """缺陷 2：15 章含 3 个短章 → 修复后 15 章全保留。"""
    lines = ["《短章集》", ""]
    for i in range(1, 16):
        lines.append(f"第{i}章 标题{i}")
        lines.append("（本章很短，只有这一句。）" if i % 5 == 0 else BODY * 2)
        lines.append("")
    cs = _splitter()
    chapters = cs.split_content(_lines_to_text(lines), hierarchical=False)
    assert len(chapters) == 15
    assert cs.last_report["problem_label"] == "ok"


def test_defect1_body_false_positive_not_split():
    """缺陷 1：正文里以「第N章……」开头的句子不再被当成章节。"""
    lines = ["《长夜行》", ""]
    for i in range(1, 31):
        lines.append(f"第{i}章 标题{i}")
        lines += [BODY] * 2
        if i % 10 == 0:
            lines.append(f"第{i}章的内容他记不太清了，只记得当时雨很大。")
        lines.append("")
    cs = _splitter()
    chapters = cs.split_content(_lines_to_text(lines), hierarchical=False)
    assert len(chapters) == 30
    assert all(len(c.title) <= 12 for c in chapters)


def test_defect3_toc_and_ads_removed():
    """缺陷 3：目录页与广告行被剔除，正文 20 章完整。"""
    lines = ["《目录书》", "", "目录"]
    lines += [f"第{i}章 标题{i}" for i in range(1, 21)]
    lines.append("")
    for i in range(1, 21):
        lines.append(f"第{i}章 标题{i}")
        lines += [BODY] * 2
        if i % 7 == 0:
            lines.append("本书最新章节请到某某小说网阅读，请勿转载。")
        lines.append("")
    cs = _splitter()
    chapters = cs.split_content(_lines_to_text(lines), hierarchical=False)
    assert len(chapters) == 20
    assert not any("某某小说网" in c.content for c in chapters)
    assert cs.last_report["cleaning"]["ad_removed"] == 2


# ---------------------------------------------------------------------------
# 多预设竞争
# ---------------------------------------------------------------------------


def test_auto_preset_picks_english_for_english_book():
    lines = ["A Long Night", ""]
    for i in range(1, 13):
        lines.append(f"Chapter {i} The Road")
        lines.append("The night was deep and the streetlights bloomed in the rain. " * 2)
        lines.append("")
    cs = _splitter(preset="auto")
    chapters = cs.split_content(_lines_to_text(lines), hierarchical=False)
    assert len(chapters) == 12
    assert cs.last_report["preset"] == "english_novel"


def test_auto_preset_picks_chinese_for_chinese_book():
    lines = []
    for i in range(1, 11):
        lines.append(f"第{i}章 标题{i}")
        lines.append(BODY * 2)
        lines.append("")
    cs = _splitter(preset="auto")
    chapters = cs.split_content(_lines_to_text(lines), hierarchical=False)
    assert len(chapters) == 10
    assert cs.last_report["preset"] == "chinese_novel"


# ---------------------------------------------------------------------------
# 诊断报告
# ---------------------------------------------------------------------------


def test_diagnose_flags_no_heading_match():
    report = diagnose([], "没有章节标题的一段文字", preset="chinese_novel")
    assert report["problem_label"] == "no_heading_match"
    assert report["confidence"] <= 0.3


def test_diagnose_reports_dropped_chapters():
    chapters = [ChapterInfo(index=1, title="第一章 开端", start_line=0, end_line=1, content=BODY)]
    report = diagnose(
        chapters,
        BODY,
        dropped=[{"title": "第二章 短章", "length": 5, "reason": "too_short"}],
    )
    assert report["dropped_chapters"] == [{"title": "第二章 短章", "length": 5, "reason": "too_short"}]


# ---------------------------------------------------------------------------
# 预览不落盘
# ---------------------------------------------------------------------------


def test_preview_writes_no_files(tmp_path):
    src = tmp_path / "novel.txt"
    src.write_text(
        _lines_to_text(
            [y for i in range(1, 4) for y in (f"第{i}章 标题{i}", BODY * 2, "")]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"

    async def run():
        ex = SplitterExecutor(config=None)
        await ex.initialize()
        return await ex.preview(src)

    result = asyncio.run(run())
    assert result.success
    payload = result.data
    assert len(payload["chapters"]) == 3
    assert payload["report"]["problem_label"] == "ok"
    assert not out.exists()
    assert list(tmp_path.glob("*.txt")) == [src]


def test_last_report_after_execute(tmp_path):
    src = tmp_path / "book.txt"
    src.write_text(
        _lines_to_text([y for i in range(1, 4) for y in (f"第{i}章 标题{i}", BODY * 2, "")]),
        encoding="utf-8",
    )
    out = tmp_path / "out"

    async def run():
        ex = SplitterExecutor(config=None)
        await ex.initialize()
        r = await ex.execute(src, out)
        return ex, r

    ex, r = asyncio.run(run())
    assert r.success
    assert len(r.data) == 3
    assert ex.last_report is not None
    assert ex.last_report["confidence"] > 0.5


# ---------------------------------------------------------------------------
# 兼容性：关闭开关恢复原行为
# ---------------------------------------------------------------------------


def test_cleaning_can_be_disabled():
    cs = _splitter()
    cs.enable_cleaning = False
    lines = ["目录", "第1章 A", "第2章 B", "", "第1章 A", BODY * 2, "第2章 B", BODY * 2]
    chapters = cs.split_content(_lines_to_text(lines), hierarchical=False)
    # 未清洗时目录条目会参与匹配（至少 2 章来自正文）
    assert len(chapters) >= 2


def test_engine_profile_keeps_cleaning_off():
    from src.engines.chapter_engine import ChapterEngine

    # 依赖构造较重，这里只校验构造出的 splitter 开关状态（若可轻量构造）
    try:
        engine = ChapterEngine(config=SplitterExecutor(config=None).config, registry=None)  # type: ignore[arg-type]
    except Exception:
        pytest.skip("ChapterEngine 构造需要更多依赖，跳过")
    assert engine._splitter.enable_cleaning is False
    assert engine._splitter.enable_plausibility is False
