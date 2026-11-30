package ppc_text

/*
 * 文本归一化（M3 / T3.1）。
 *
 * 对齐 Python: src/text/normalizer.py。
 *  - 内置变换：换行统一 / 全角→半角标点 / 空白折叠 / 行首尾去空 / 空行压缩 / SSML 清洗
 *  - 规则链：date → unit → special_symbol → english_abbrev → number（顺序关键）
 *  - apply 前快照原文，rollback 完全还原
 */

import std.collection.ArrayList
import std.convert.Parsable
import std.math.ceil
import std.regex.Regex
import std.regex.RegexFlag

// P2-11：内置变换不可逆，apply 前把原文存成特殊记录
public const BUILTIN_PRE_RECORD_NAME = "__builtin_pre__"

// ============================ 中文数字转写 ============================

let DIGITS_CN = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]
let UNITS_CN = ["", "十", "百", "千"]
let BIG_UNITS_CN = ["", "万", "亿", "兆"]

// 0..9999 转中文
func convertFourDigits(n: Int64): String {
    if (n == 0) {
        return "零"
    }
    var digits = ArrayList<Int64>()
    var v = n
    while (v > 0) {
        digits.add(v % 10)
        v /= 10
    }
    var parts = ArrayList<String>()
    var zeroPending = false
    for (i in 0..digits.size) {
        let digit = digits[i]
        if (digit == 0) {
            zeroPending = true
            continue
        }
        if (zeroPending && parts.size > 0) {
            parts.add("零")
            zeroPending = false
        }
        let unit = if (i < UNITS_CN.size) { UNITS_CN[i] } else { "" }
        parts.add(DIGITS_CN[digit] + unit)
    }
    // parts 是从低位到高位；reverse 拼接
    var sb = StringBuilder()
    var i = parts.size - 1
    while (i >= 0) {
        sb.append(parts[i])
        i -= 1
    }
    sb.toString()
}

// 非负整数转中文（万/亿/兆）
func convertBigNumber(n: Int64): String {
    if (n == 0) {
        return "零"
    }
    var groups = ArrayList<Int64>()
    var v = n
    while (v > 0) {
        groups.add(v % 10000)
        v /= 10000
    }
    var parts = ArrayList<String>()
    var i = groups.size - 1
    while (i >= 0) {
        let group = groups[i]
        if (group == 0) {
            i -= 1
            continue
        }
        let unit = if (Int64(i) < BIG_UNITS_CN.size) { BIG_UNITS_CN[i] } else { "" }
        parts.add(convertFourDigits(group) + unit)
        i -= 1
    }
    var sb = StringBuilder()
    for (p in parts) {
        sb.append(p)
    }
    sb.toString()
}

// 整数字符串转中文
public func intToCn(value: String): String {
    if (value.size == 0) {
        return value
    }
    var v = value
    let negative = v.startsWith("-")
    if (negative) {
        v = v[1..v.size]
    }
    if (v == "0") {
        if (negative) {
            return "负零"
        }
        return "零"
    }
    let n = Int64.parse(v)
    var cn = ""
    if (n < 10) {
        cn = DIGITS_CN[n]
    } else if (n < 20) {
        cn = if (n > 10) { "十" + DIGITS_CN[n - 10] } else { "十" }
    } else {
        cn = convertBigNumber(n)
    }
    return if (negative) { "负" + cn } else { cn }
}

// 整数或小数字符串转中文（"5.5" → 五点五）
public func decimalToCn(value: String): String {
    if (!value.contains(".")) {
        return intToCn(value)
    }
    var v = value
    let negative = v.startsWith("-")
    if (negative) {
        v = v[1..v.size]
    }
    let dot = findFrom(v, ".", 0)
    let integerPart = v[0..dot.getOrThrow()]
    let fractionPart = v[dot.getOrThrow() + 1..v.size]
    let intCn = if (integerPart.size > 0) { intToCn(integerPart) } else { "零" }
    var fracSb = StringBuilder()
    for (r in fractionPart.toRuneArray()) {
        if (isAsciiDigitRune(r)) {
            fracSb.append(DIGITS_CN[Int64(UInt32(r)) - Int64(UInt32(r'0'))])
        }
    }
    (if (negative) { "负" } else { "" }) + intCn + "点" + fracSb.toString()
}

// ============================ 替换记录 ============================

public struct ReplaceRecord {
    public let original: String
    public let replacement: String

    init(original: String, replacement: String) {
        this.original = original
        this.replacement = replacement
    }
}

// 规则名枚举（对齐 Python 规则注册表，顺序即默认执行顺序）
public enum NormalizeRule {
    | Date
    | UnitRule
    | SpecialSymbol
    | EnglishAbbrev
    | Number

    public func name(): String {
        match (this) {
            case Date => "date"
            case UnitRule => "unit"
            case SpecialSymbol => "special_symbol"
            case EnglishAbbrev => "english_abbrev"
            case Number => "number"
        }
    }
}

// 规则应用记录
public struct RuleRecord {
    public let ruleName: String
    public let replacements: ArrayList<ReplaceRecord>
    public let snapshot: Option<String> // BUILTIN_PRE 快照

    init(ruleName: String, replacements!: ArrayList<ReplaceRecord> = ArrayList<ReplaceRecord>(),
        snapshot!: Option<String> = None) {
        this.ruleName = ruleName
        this.replacements = replacements
        this.snapshot = snapshot
    }
}

// 规则链结果
public class RuleChainResult {
    public let text: String
    public let records: ArrayList<RuleRecord>

    init(text: String, records: ArrayList<RuleRecord>) {
        this.text = text
        this.records = records
    }

    // 回滚：优先返回内置快照（完全还原）；否则按逆序做 best-effort 还原
    public func rollback(): String {
        for (r in records) {
            if (r.ruleName == BUILTIN_PRE_RECORD_NAME) {
                match (r.snapshot) {
                    case Some(s) => return s
                    case None => ()
                }
            }
        }
        var current = this.text
        var i = records.size - 1
        while (i >= 0) {
            let rec = records[i]
            if (rec.ruleName == BUILTIN_PRE_RECORD_NAME) {
                i -= 1
                continue
            }
            // 逆序替换回来（每个 replacement 只替换第一次出现）
            var j = rec.replacements.size - 1
            while (j >= 0) {
                let item = rec.replacements[j]
                current = replaceFirstOccurrence(current, item.replacement, item.original)
                j -= 1
            }
            i -= 1
        }
        return current
    }
}

// 只替换第一次出现的子串
public func replaceFirstOccurrence(haystack: String, needle: String, replacement: String): String {
    if (needle.size == 0) {
        return haystack
    }
    match (findFrom(haystack, needle, 0)) {
        case None => return haystack
        case Some(idx) =>
            return haystack[0..idx] + replacement + haystack[idx + needle.size..haystack.size]
    }
}

// 用正则 findAll 逐个替换（回调式；位置为字节偏移，结果字符串拼接）
func regexReplaceAll(input: String, pattern: Regex, callback: (String, ArrayList<String>) -> String,
    log!: ArrayList<ReplaceRecord>): String {
    let matches = pattern.findAll(input, group: true)
    if (matches.size == 0) {
        return input
    }
    var sb = StringBuilder()
    var cursor = 0
    for (m in matches) {
        let pos = m.matchPosition()
        let full = m.matchString(0)
        let groups = ArrayList<String>()
        var gi = 1
        while (gi <= m.groupCount()) {
            groups.add(m.matchString(Int64(gi)))
            gi += 1
        }
        let replacement = callback(full, groups)
        sb.append(input[cursor..pos.start])
        sb.append(replacement)
        cursor = pos.end
        log.add(ReplaceRecord(full, replacement))
    }
    sb.append(input[cursor..input.size])
    return sb.toString()
}

// ============================ 内置规则实现 ============================

let DATE_RE = Regex("(\\d{4})[-/年.](\\d{1,2})[-/月.](\\d{1,2})日?", [RegexFlag.Unicode])
let UNIT_RE = Regex("(\\d+(?:\\.\\d+)?)(kg|km|cm|mm|m|gb|mb|kb|tb|hz|khz|mhz|ghz|°c|℃|℉|元|块|毛|分|角|个|只|条|杯|碗|公里|米|厘米|毫米|千克|克|斤|两|秒|分钟|小时|天|周|月|年)\\b",
    [RegexFlag.Unicode, RegexFlag.IgnoreCase])
let URL_RE = Regex("https?://[^\\s]+", [RegexFlag.Unicode, RegexFlag.IgnoreCase])
let EMAIL_RE = Regex("[\\w.+-]+@[\\w-]+\\.[\\w.-]+", [RegexFlag.Unicode])
let ORDINAL_RE = Regex("\\b(\\d+)(st|nd|rd|th)\\b", [RegexFlag.Unicode, RegexFlag.IgnoreCase])
let DIGIT_RUN_RE = Regex("\\d+", [RegexFlag.Unicode])
let WHITESPACE_RE = Regex("[ \\t]+", [RegexFlag.Unicode])
let MULTI_NEWLINE_RE = Regex("\\n{3,}", [RegexFlag.Unicode])
let SSML_XML_RE = Regex("<(?:speak|voice|prosody|break|emphasis|say-as|phonetic|audio|p|s|sub|mark|bookmark|lang|xml:[^>]*)[^>]*>",
    [RegexFlag.Unicode, RegexFlag.IgnoreCase])
let SELF_CLOSING_RE = Regex("<[^>]+/>", [RegexFlag.Unicode])
let GENERIC_TAG_RE = Regex("<[^>]*>", [RegexFlag.Unicode])

let EN_ABBREVIATIONS: ArrayList<(String, String)> = buildAbbrs()

func buildAbbrs(): ArrayList<(String, String)> {
    let l = ArrayList<(String, String)>()
    let pairs: Array<(String, String)> = [("Mr.", "Mister"), ("Mrs.", "Misses"), ("Ms.", "Miss"),
        ("Dr.", "Doctor"), ("Prof.", "Professor"), ("St.", "Saint"), ("vs.", "versus"),
        ("etc.", "et cetera"), ("e.g.", "for example"), ("i.e.", "that is"),
        ("Inc.", "Incorporated"), ("Ltd.", "Limited"), ("Co.", "Company"), ("Corp.", "Corporation")]
    for (p in pairs) {
        l.add(p)
    }
    return l
}

func applyDateRule(text: String, log: ArrayList<ReplaceRecord>): String {
    regexReplaceAll(text, DATE_RE, {
        full: String, groups: ArrayList<String> =>
            try {
                let cn = intToCn(groups[0]) + "年" + intToCn(groups[1]) + "月" + intToCn(groups[2]) + "日"
                return cn
            } catch (_: Exception) {
                return full
            }
    }, log: log)
}

func applyUnitRule(text: String, log: ArrayList<ReplaceRecord>): String {
    regexReplaceAll(text, UNIT_RE, {
        full: String, groups: ArrayList<String> =>
            try {
                return decimalToCn(groups[0]) + groups[1]
            } catch (_: Exception) {
                return full
            }
    }, log: log)
}

func applySpecialSymbolRule(text: String, log: ArrayList<ReplaceRecord>): String {
    var result = regexReplaceAll(text, URL_RE, {
        full: String, _: ArrayList<String> => "链接"
    }, log: log)
    result = regexReplaceAll(result, EMAIL_RE, {
        full: String, _: ArrayList<String> => "邮箱地址"
    }, log: log)
    // 序数词：1st/2nd/3rd…（词首数字 → 英文序数）
    result = regexReplaceAll(result, ORDINAL_RE, {
        full: String, groups: ArrayList<String> =>
            let num = groups[0]
            let word = match (num) {
                case "1" => "first"
                case "2" => "second"
                case "3" => "third"
                case "5" => "fifth"
                case "8" => "eighth"
                case "9" => "ninth"
                case "12" => "twelfth"
                case _ => num + "th"
            }
            word
    }, log: log)
    return result
}

func applyEnglishAbbrevRule(text: String, log: ArrayList<ReplaceRecord>): String {
    var result = text
    for ((abbr, full) in EN_ABBREVIATIONS) {
        if (result.contains(abbr)) {
            result = replaceFirstOccurrence(result, abbr, full)
            log.add(ReplaceRecord(abbr, full))
        }
    }
    return result
}

func applyNumberRule(text: String, log: ArrayList<ReplaceRecord>): String {
    regexReplaceAll(text, DIGIT_RUN_RE, {
        full: String, _: ArrayList<String> => intToCn(full)
    }, log: log)
}

// ============================ 配置与主类 ============================

public struct TextNormalizationConfig {
    public var enableWhitespaceNormalization = true
    public var enableLinebreakNormalization = true
    public var enablePunctuationNormalization = true
    public var enableTrimWhitespace = true
    public var enableEmptyLineNormalization = true
    public var enableSsmlXmlCleaning = false
    public var maxConsecutiveEmptyLines: Int64 = 2

    public init() {}
}

public class TextNormalizer {
    private var config = TextNormalizationConfig()
    private let enabledRules: ArrayList<NormalizeRule> // 默认全部规则（顺序固定）

    public init(config!: Option<TextNormalizationConfig> = None,
        rules!: Option<ArrayList<NormalizeRule>> = None) {
        match (config) {
            case Some(c) => this.config = c
            case None => ()
        }
        this.enabledRules = match (rules) {
            case Some(rs) => rs
            case None =>
                let l = ArrayList<NormalizeRule>()
                for (r in [NormalizeRule.Date, NormalizeRule.UnitRule, NormalizeRule.SpecialSymbol,
                    NormalizeRule.EnglishAbbrev, NormalizeRule.Number]) {
                    l.add(r)
                }
                l
        }
    }

    public func setWhitespaceNormalization(b: Bool): Unit { this.config.enableWhitespaceNormalization = b }
    public func setLinebreakNormalization(b: Bool): Unit { this.config.enableLinebreakNormalization = b }
    public func setPunctuationNormalization(b: Bool): Unit { this.config.enablePunctuationNormalization = b }
    public func setTrimWhitespace(b: Bool): Unit { this.config.enableTrimWhitespace = b }
    public func setSsmlXmlCleaning(b: Bool): Unit { this.config.enableSsmlXmlCleaning = b }
    public func setEmptyLineNormalization(b: Bool, maxLines!: Option<Int64> = None): Unit {
        this.config.enableEmptyLineNormalization = b
        match (maxLines) {
            case Some(n) => this.config.maxConsecutiveEmptyLines = n
            case None => ()
        }
    }

    // 向后兼容入口：仅返回字符串
    public func normalize(text: String): String {
        this.apply(text).text
    }

    // 应用所有启用的变换，返回带 records 的结果（首记录为原文快照）
    public func apply(text: String): RuleChainResult {
        if (text.size == 0) {
            return RuleChainResult(text, ArrayList<RuleRecord>())
        }
        var result = text
        if (this.config.enableSsmlXmlCleaning) {
            result = cleanSsmlXml(result)
        }
        if (this.config.enableLinebreakNormalization) {
            result = normalizeLinebreaks(result)
        }
        if (this.config.enablePunctuationNormalization) {
            result = normalizePunctuations(result)
        }
        if (this.config.enableWhitespaceNormalization) {
            result = normalizeWhitespace(result)
        }
        if (this.config.enableTrimWhitespace) {
            result = trimWhitespaceLines(result)
        }
        if (this.config.enableEmptyLineNormalization) {
            result = this.normalizeEmptyLines(result)
        }
        // 规则链
        let records = ArrayList<RuleRecord>()
        records.add(RuleRecord(BUILTIN_PRE_RECORD_NAME, snapshot: Some(text)))
        var current = result
        for (rule in this.enabledRules) {
            let log = ArrayList<ReplaceRecord>()
            let newText = match (rule) {
                case NormalizeRule.Date => applyDateRule(current, log)
                case NormalizeRule.UnitRule => applyUnitRule(current, log)
                case NormalizeRule.SpecialSymbol => applySpecialSymbolRule(current, log)
                case NormalizeRule.EnglishAbbrev => applyEnglishAbbrevRule(current, log)
                case NormalizeRule.Number => applyNumberRule(current, log)
            }
            records.add(RuleRecord(rule.name(), replacements: log))
            current = newText
        }
        return RuleChainResult(current, records)
    }

    public func rollback(result: RuleChainResult): String {
        result.rollback()
    }

    // ---------------- 静态变换 ----------------

    // 换行统一为 LF
    public static func normalizeLinebreaks(text: String): String {
        text.replace("\r\n", "\n").replace("\r", "\n")
    }

    // 全角标点 → 半角
    public static func normalizePunctuations(text: String): String {
        var sb = StringBuilder()
        for (r in text.toRuneArray()) {
            let c = UInt32(r)
            let mapped = match (c) {
                case 0xFF0Cu32 => Some(ru(","))
                case 0x3002u32 => Some(ru("."))
                case 0xFF01u32 => Some(ru("!"))
                case 0xFF1Fu32 => Some(ru("?"))
                case 0xFF1Bu32 => Some(ru(";"))
                case 0xFF1Au32 => Some(ru(":"))
                case 0xFF08u32 => Some(ru("("))
                case 0xFF09u32 => Some(ru(")"))
                case 0x3010u32 => Some(ru("["))
                case 0x3011u32 => Some(ru("]"))
                case 0x300Cu32 => Some(r'“')
                case 0x300Du32 => Some(r'”')
                case 0x300Eu32 => Some(r'‘')
                case 0x300Fu32 => Some(r'’')
                case 0x3001u32 => Some(ru(","))
                case 0x2026u32 => Option<Rune>.None // … → ...
                case 0x2014u32 => Some(r'—') // — 保持
                case 0x3008u32 => Some(ru("<"))
                case 0x3009u32 => Some(ru(">"))
                case 0x3000u32 => Some(ru(" "))
                case _ => Option<Rune>.None
            }
            match (mapped) {
                case Some(m) => sb.append(m)
                case None =>
                    if (c == 0x2026u32) {
                        sb.append("...")
                    } else {
                        sb.append(r)
                    }
            }
        }
        sb.toString()
    }

    // 折叠连续空格/制表符
    public static func normalizeWhitespace(text: String): String {
        replaceAllRegex(text, WHITESPACE_RE, " ")
    }

    // 每行去首尾空白
    public static func trimWhitespaceLines(text: String): String {
        let lines = text.split("\n", removeEmpty: false)
        var parts = ArrayList<String>()
        for (i in 0..lines.size) {
            parts.add(trimSpaces(lines[i]))
        }
        stringJoinText(parts, "\n")
    }

    // 压缩连续空行到上限
    public func normalizeEmptyLines(text: String): String {
        let lines = text.split("\n", removeEmpty: false)
        var result = ArrayList<String>()
        var emptyCount = 0
        for (i in 0..lines.size) {
            let line = lines[i]
            if (line.size > 0) {
                emptyCount = 0
                result.add(line)
            } else if (emptyCount < this.config.maxConsecutiveEmptyLines) {
                emptyCount += 1
                result.add(line)
            }
        }
        stringJoinText(result, "\n")
    }

    // 移除 SSML/XML 标签
    public static func cleanSsmlXml(text: String): String {
        var cleaned = replaceAllRegex(text, SSML_XML_RE, "")
        cleaned = replaceAllRegex(cleaned, SELF_CLOSING_RE, "")
        replaceAllRegex(cleaned, GENERIC_TAG_RE, "")
    }
}

// 用固定串替换全部匹配
func replaceAllRegex(input: String, pattern: Regex, replacement: String): String {
    let matches = pattern.findAll(input)
    if (matches.size == 0) {
        return input
    }
    var sb = StringBuilder()
    var cursor = 0
    for (m in matches) {
        let pos = m.matchPosition()
        sb.append(input[cursor..pos.start])
        sb.append(replacement)
        cursor = pos.end
    }
    sb.append(input[cursor..input.size])
    sb.toString()
}

func stringJoinText(parts: ArrayList<String>, sep: String): String {
    var sb = StringBuilder()
    for (i in 0..parts.size) {
        if (i > 0) {
            sb.append(sep)
        }
        sb.append(parts[i])
    }
    sb.toString()
}

// rune 字面量辅助：从 String 取第一个 rune
func ru(s: String): Rune {
    let rs = s.toRuneArray()
    rs[0]
}
