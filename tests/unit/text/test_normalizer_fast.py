"""TextNormalizer 快速路径回归测试。

背景：``normalize`` 原先经 ``apply`` 构造 rollback 快照与全部规则 records，
并对每个规则无条件全量扫描。优化后：
* ``normalize`` 走 ``RuleChain.apply_text``（无 records）与门控跳过；
* 结果与 ``apply(text).text`` 逐字节一致（含自定义规则/各开关）；
* 行 trim + 空行折叠融合为单次分行；
* 全角标点改正则映射（语义与原 str.translate 相同）。
"""

from __future__ import annotations

import pytest

from src.text.normalizer import (
    _FULLWIDTH_TO_HALFWIDTH,
    RuleChain,
    TextNormalizationConfig,
    TextNormalizer,
)

_CORPUS = [
    "",
    "你好，世界！",
    "  hello   world  ",
    "a\r\nb\rc",
    "a   b\t\tc",
    "会议日期2024-01-05召开，价格5.5kg和2米",
    "Mr. Smith 和 Dr. Wang 去了 St. Louis，etc.",
    "访问 https://example.com/a?b=1 或发邮件 foo@example.com，第1st名",
    "   \n\n\n   \n正文  \n\n\n\n下一段\t\n",
    "a\u3000b，全角ＡＢＣ１２３！？；：（）【】「」『』《》…—、",
    "こんにちは世界😀中文",
    "编号12345678901234567890很大",
]


@pytest.mark.parametrize("text", _CORPUS)
def test_normalize_equals_apply_text(text):
    norm = TextNormalizer()
    assert norm.normalize(text) == norm.apply(text).text


@pytest.mark.parametrize(
    "cfg",
    [
        TextNormalizationConfig(enable_ssml_xml_cleaning=True),
        TextNormalizationConfig(enable_whitespace_normalization=False),
        TextNormalizationConfig(enable_linebreak_normalization=False),
        TextNormalizationConfig(enable_punctuation_normalization=False),
        TextNormalizationConfig(enable_trim_whitespace=False),
        TextNormalizationConfig(enable_empty_line_normalization=False),
        TextNormalizationConfig(max_consecutive_empty_lines=0),
        TextNormalizationConfig(max_consecutive_empty_lines=1),
        TextNormalizationConfig(
            enable_whitespace_normalization=False, enable_empty_line_normalization=False
        ),
    ],
)
@pytest.mark.parametrize("text", _CORPUS)
def test_normalize_equals_apply_under_flag_matrix(cfg, text):
    norm = TextNormalizer(cfg)
    assert norm.normalize(text) == norm.apply(text).text


def test_ssml_cleaning_fast_path_equal():
    norm = TextNormalizer(enable_ssml_xml_cleaning=True)
    text = "<speak>你好<break time='1s'/>世界</speak>"
    assert norm.normalize(text) == norm.apply(text).text


def test_custom_rule_with_gate_and_without_gate():
    class GateRule:
        name = "gate_rule"
        gate_key = "custom"

        def __init__(self) -> None:
            self.calls = 0

        def can_apply(self, text: str) -> bool:
            return "触发" in text

        def apply(self, text: str):
            self.calls += 1
            return text.replace("触发", "命中"), {}

    class PlainRule:
        name = "plain_rule"

        def __init__(self) -> None:
            self.calls = 0

        def apply(self, text: str):
            self.calls += 1
            return text + "!", {}

    chain = RuleChain(rule_names=[])
    gate = GateRule()
    plain = PlainRule()
    chain.add(gate)
    chain.add(plain)
    norm = TextNormalizer(rule_chain=chain)

    assert norm.normalize("无关键字") == "无关键字!"
    assert gate.calls == 0
    assert plain.calls == 1

    out = norm.normalize("有触发词")
    assert out == "有命中词!"
    assert gate.calls == 1
    assert norm.apply("有触发词").text == out


def test_rule_chain_apply_text_matches_apply():
    chain = RuleChain()
    for text in _CORPUS:
        assert chain.apply_text(text) == chain.apply(text).text


def test_punctuation_mapping_semantics_unchanged():
    norm = TextNormalizer(enable_trim_whitespace=False, enable_empty_line_normalization=False)
    text = "".join(_FULLWIDTH_TO_HALFWIDTH.keys()) + "abc"
    expected = "".join(_FULLWIDTH_TO_HALFWIDTH[k] for k in _FULLWIDTH_TO_HALFWIDTH) + "abc"
    assert norm.normalize_punctuations(text) == expected
    assert norm.normalize_punctuations("plain text") == "plain text"
