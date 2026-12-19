"""TextSegmenter.sanitize 快速路径回归测试。

背景：``sanitize`` 逐字符调用 ``_is_control_char``（逐字符 regex）与
``_is_oov_char``，10 MB 中文文本实测 9.4 s（2.2 MB/s）。快速路径先用
C 层正则定位非安全字符，常见中文网文零命中直接返回原文。本文件锁住：
* 安全字符区间内每个字符都不会被过滤（不变式）；
* 含异常字符的混合文本与旧逐字符实现结果逐字节一致（各开关组合）；
* 纯安全文本走零转换快速路径（返回同一对象）。
"""

from __future__ import annotations

import pytest

from src.text.segmenter import TextSegmenter

# 与 segmenter._SAFE_SANITIZE_CHARS 对应的区间
_SAFE_RANGES = [
    (0x09, 0x0A),
    (0x0D, 0x0D),
    (0x20, 0x7E),
    (0x2000, 0x200A),
    (0x2010, 0x2027),
    (0x3000, 0x303F),
    (0x3040, 0x30FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xAC00, 0xD7AF),
    (0xF900, 0xFAFF),
    (0xFF01, 0xFF60),
]


def _slow_sanitize(seg: TextSegmenter, text: str) -> str:
    """旧逐字符实现（语义参照）。"""
    out: list[str] = []
    for ch in text:
        if seg._is_control_char(ch):
            if seg._strip_control:
                continue
            if seg._control_placeholder:
                out.append(seg._control_placeholder)
            continue
        if seg._is_oov_char(ch):
            if seg._strip_oov:
                continue
            if seg._oov_placeholder:
                out.append(seg._oov_placeholder)
            continue
        out.append(ch)
    return "".join(out)


def test_safe_ranges_never_filtered():
    seg = TextSegmenter()
    for lo, hi in _SAFE_RANGES:
        for cp in range(lo, hi + 1):
            ch = chr(cp)
            assert not seg._is_control_char(ch), hex(cp)
            assert not seg._is_oov_char(ch), hex(cp)


def test_clean_text_fast_path_returns_same_object():
    seg = TextSegmenter()
    text = "第一章 开端\n\n林渊抬起头，看着远处的山峰。\n“走吧！”李明说道——不早了……\nABC abc 123\t\r\n"
    assert seg.sanitize(text) is text
    assert seg.sanitize("") == ""


@pytest.mark.parametrize("strip_control", [True, False])
@pytest.mark.parametrize("control_placeholder", ["", "[C]"])
@pytest.mark.parametrize("strip_oov", [True, False])
def test_mixed_text_matches_slow_reference(strip_control, control_placeholder, strip_oov):
    seg = TextSegmenter(
        strip_control=strip_control,
        control_placeholder=control_placeholder,
        strip_oov=strip_oov,
        oov_placeholder="·",
    )
    text = (
        "正文\u0000开头\u000b内容\u007f继续\u200b零宽\u202e方向"
        "\ue000私用\u3042かな\uac00한자\u4e2d文"
        "，。！？【】“”…—ＡＢＣ１２３😀"
        "\n\r\t normal ASCII 123 !@#\u00ad\u0301"
    )
    assert seg.sanitize(text) == _slow_sanitize(seg, text)
    assert seg.sanitize(text) == seg.sanitize(text)


def test_whitelist_and_custom_punctuations_preserved():
    seg = TextSegmenter(whitelist_chars={"★"}, strip_oov=False, oov_placeholder="·")
    text = "a★b\u4e2d"
    assert seg.sanitize(text) == text
    seg2 = TextSegmenter(punctuations=["。", "！"], strip_oov=False)
    assert seg2.sanitize("你好，世界！") == "你好，世界！"


def test_dirty_text_only_processes_unsafe_chars():
    seg = TextSegmenter()
    mixed = "安全中文内容" * 100 + "\u0000" + "更多内容" * 100
    assert seg.sanitize(mixed) == "安全中文内容" * 100 + "更多内容" * 100
