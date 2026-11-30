package ppc_text

import std.convert.Parsable

/*
 * 文本分段器（M3 / T3.1）。
 *
 * 对齐 Python: src/text/segmenter.py。
 *  - 四种策略：length / punctuation / hybrid / chapter_aware
 *  - OOV / 控制字符过滤 + 白名单保护
 *  - 全部以 rune（Unicode 码点）计数与索引，保证与 Python 码点语义一致（R5）
 */

import std.collection.ArrayList
import std.collection.HashSet

// ================================ 字符集 ================================

// C0/C1 控制字符（保留 \t \n \r 作为行分隔）
func isControlRune(r: Rune): Bool {
    let c = UInt32(r)
    return (c >= 0x0000u32 && c <= 0x0008u32) || (c == 0x000Bu32) || (c == 0x000Cu32) ||
        (c >= 0x000Eu32 && c <= 0x001Fu32) || (c >= 0x007Fu32 && c <= 0x009Fu32) ||
        (c >= 0x200Bu32 && c <= 0x200Fu32) || (c >= 0x202Au32 && c <= 0x202Eu32) ||
        (c >= 0x2060u32 && c <= 0x206Fu32) || (c == 0xFEFFu32)
}

// 默认白名单字符（数学符号、表情占位、emoji 等）
public let DEFAULT_WHITELIST_CHARS: HashSet<Rune> = buildWhitelist()

func buildWhitelist(): HashSet<Rune> {
    let s = "±×÷·°′″‰‱℃℉←→↑↓↔↕⇒⇔√∛∜∞∠∽≅≈≡≠≤≥⊂⊃⊆⊇∩∪∧∨¬∃∀∑∏∫∮∝" +
        "αβγδεζηθικλμνξοπρστυφχψω" +
        "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ" +
        "①②③④⑤⑥⑦⑧⑨⑩" +
        "■□▲△▼▽◆◇○●★☆♥♦♣♠♪♫" +
        "🤖😀😁😂🤣😃😄😅😆😉😊😋😎😍😘🥰😗😙😚🙂🤗🤩🤔🤨😐😑😶🙄😏😣😥😮🤐😯😪😫😴😌😛😜😝🤤" +
        "👋🤚🖐✋🖖👌🤌🤏✌🤞🤟🤘🤙👈👉👆🖕👇☝👍👎✊👊🤛🤜👏🙌👐🤲🤝🙏✍" +
        "💰💵💴💶💷💸💳💎⚙🔧🔨⚒🛠⚔🔪"
    let set = HashSet<Rune>()
    for (r in s.toRuneArray()) {
        set.add(r)
    }
    return set
}

// 默认 OOV 占位符
public const DEFAULT_OOV_PLACEHOLDER = "·"

// 默认控制字符替换占位符（空串）
public const DEFAULT_CONTROL_PLACEHOLDER = ""

public let DEFAULT_PUNCTUATIONS: ArrayList<String> = buildDefaultPunctuations()

func buildDefaultPunctuations(): ArrayList<String> {
    let l = ArrayList<String>()
    for (p in ["。", "！", "？", "；", "，", "、", "……", "——", ".", "!", "?", ";", ",", "\n"]) {
        l.add(p)
    }
    return l
}

// ================================ 策略枚举 ================================

public enum SplitStrategy {
    | Length
    | Punctuation
    | Hybrid
    | ChapterAware

    public func name(): String {
        match (this) {
            case Length => "length"
            case Punctuation => "punctuation"
            case Hybrid => "hybrid"
            case ChapterAware => "chapter_aware"
        }
    }

    public static func fromName(s: String): Option<SplitStrategy> {
        if (s == "length") {
            return Some(Length)
        }
        if (s == "punctuation") {
            return Some(Punctuation)
        }
        if (s == "hybrid") {
            return Some(Hybrid)
        }
        if (s == "chapter_aware") {
            return Some(ChapterAware)
        }
        return None
    }
}

// ============================ 合并过短片段 ============================

/*
 * 合并过短片段到前一片段（全库唯一定义）。
 * 合并条件：合并后不超 max_length（含分隔符），且当前片段短于 min_length。
 */
public func mergeShortSegments(segments: ArrayList<String>, maxLength: Int64,
    minLength: Int64, separator!: String = "\n"): ArrayList<String> {
    let merged = ArrayList<String>()
    if (segments.size <= 1) {
        for (s in segments) {
            merged.add(s)
        }
        return merged
    }
    var current: Option<String> = None
    for (segment in segments) {
        var shouldMerge = false
        match (current) {
            case Some(cur) =>
                shouldMerge = cur.toRuneArray().size + segment.toRuneArray().size + 1 <= maxLength &&
                    segment.toRuneArray().size < minLength
            case None => ()
        }
        if (shouldMerge) {
            let cur = current.getOrThrow()
            current = Some(cur + separator + segment)
        } else {
            match (current) {
                case Some(cur) => merged.add(cur)
                case None => ()
            }
            current = Some(segment)
        }
    }
    match (current) {
        case Some(cur) => merged.add(cur)
        case None => ()
    }
    return merged
}

// ============================ 分段策略实现 ============================

// 策略上下文（统一构造参数）
struct StrategyCtx {
    var punctuations: HashSet<Rune> = HashSet<Rune>() // 单字符标点集（对齐 Python text[i] in list 行为）
    let minLength: Int64
    let separator: String

    init(punctuations!: Option<ArrayList<String>> = None, minLength!: Int64 = 100,
        separator!: String = "\n") {
        match (punctuations) {
            case Some(ps) =>
                for (p in ps) {
                    // Python：text[i] 是单字符，多字符标点（……、——）永不命中
                    let rs = p.toRuneArray()
                    if (rs.size == 1) {
                        this.punctuations.add(rs[0])
                    }
                }
            case None =>
                for (p in DEFAULT_PUNCTUATIONS) {
                    let rs = p.toRuneArray()
                    if (rs.size == 1) {
                        this.punctuations.add(rs[0])
                    }
                }
        }
        this.minLength = minLength
        this.separator = separator
    }
}

// 纯长度分段：在 maxLength 处硬切分
func splitByLength(text: Array<Rune>, maxLength: Int64, ctx: StrategyCtx): ArrayList<String> {
    let out = ArrayList<String>()
    var i = 0
    while (i < text.size) {
        let end = if (i + maxLength < text.size) { i + maxLength } else { text.size }
        let piece = runesSliceTrim(text, i, end)
        if (piece.size > 0) {
            out.add(runesToStringText(piece))
        }
        i = end
    }
    return out
}

// 标点分段：在最近的标点处切分
func splitByPunctuation(text: Array<Rune>, maxLength: Int64, ctx: StrategyCtx): ArrayList<String> {
    let chunks = ArrayList<String>()
    var start = 0
    let textLen = text.size
    while (start < textLen) {
        var end = if (start + maxLength < textLen) { start + maxLength } else { textLen }
        if (end < textLen) {
            let splitPoint = findSplitPoint(text, start, end, ctx)
            if (splitPoint > start) {
                end = splitPoint
            }
        }
        let piece = runesSliceTrim(text, start, end)
        if (piece.size > 0) {
            chunks.add(runesToStringText(piece))
        }
        start = end
    }
    return chunks
}

func findSplitPoint(text: Array<Rune>, start: Int64, end: Int64, ctx: StrategyCtx): Int64 {
    if (end - start < 2 * ctx.minLength) {
        var i = end - 1
        while (i > start) {
            if (ctx.punctuations.contains(text[i])) {
                return i + 1
            }
            i -= 1
        }
        return end
    }
    var searchStart = end - ctx.minLength
    if (start + ctx.minLength > searchStart) {
        searchStart = start + ctx.minLength
    }
    var i = end - 1
    while (i >= searchStart) {
        if (ctx.punctuations.contains(text[i])) {
            return i + 1
        }
        i -= 1
    }
    return end
}

// 混合策略：优先标点切分，超长时退化到长度切分
func splitHybrid(text: Array<Rune>, maxLength: Int64, ctx: StrategyCtx): ArrayList<String> {
    let segments = splitByPunctuation(text, maxLength, ctx)
    let out = ArrayList<String>()
    for (seg in segments) {
        if (seg.toRuneArray().size > maxLength) {
            let sub = splitByLength(seg.toRuneArray(), maxLength, ctx)
            for (s in sub) {
                out.add(s)
            }
        } else {
            out.add(seg)
        }
    }
    return out
}

// 章节标题模式（对齐 Python _CHAPTER_PATTERNS 的正则语义，手工实现）
func isChapterHeading(line: String): Bool {
    let stripped = line.trimAsciiAndCjkSpace()
    if (stripped.size == 0) {
        return false
    }
    let rs = stripped.toRuneArray()
    // 模式 1：第 + 数字/中文数词 + 章篇節节回集部卷
    if (rs.size >= 2 && rs[0] == r'第') {
        var i = 1
        let digits = "一二两三四五六七八九十百千万亿零〇"
        while (i < rs.size && (isAsciiDigitRune(rs[i]) || digits.contains(runeToStringText(rs[i])) ||
            rs[i] == r' ' || rs[i] == r'　')) {
            i += 1
        }
        if (i > 1 && i < rs.size) {
            let unit = runeToStringText(rs[i])
            if ("章篇節节回集部卷".contains(unit)) {
                return true
            }
        }
    }
    // 模式 2/3：Chapter N / Part N（忽略大小写）
    if (matchesWordNumber(stripped, "Chapter") || matchesWordNumber(stripped, "Part")) {
        return true
    }
    // 模式 4：Prologue|Epilogue|序章|序|引子|后记|前言|附录（词首）
    let heads = ["Prologue", "Epilogue", "prologue", "epilogue", "序章", "序", "引子", "后记", "前言", "附录"]
    for (h in heads) {
        if (stripped.startsWith(h)) {
            // 英文词需词边界：后随非字母
            if (h.size > 2) {
                return true
            }
        }
    }
    // 模式 5：(一) / （十二） 括号数词
    if (rs.size >= 3 && (rs[0] == r'(' || rs[0] == r'（')) {
        var i = 1
        let digits = "一二三四五六七八九十百千万亿零〇"
        while (i < rs.size && (isAsciiDigitRune(rs[i]) || digits.contains(runeToStringText(rs[i])))) {
            i += 1
        }
        if (i > 1 && i < rs.size && (rs[i] == r')' || rs[i] == r'）')) {
            return true
        }
    }
    // 模式 6：行首数字 + 点/空格/全角空格
    var d = 0
    while (d < rs.size && isAsciiDigitRune(rs[d])) {
        d += 1
    }
    if (d > 0 && d < rs.size && (rs[d] == r'.' || rs[d] == r' ' || rs[d] == r'　')) {
        return true
    }
    // 模式 7：第 N 話/は（日文）
    if (rs.size >= 3 && rs[0] == r'第') {
        var i = 1
        while (i < rs.size && isAsciiDigitRune(rs[i])) {
            i += 1
        }
        if (i > 1 && i < rs.size && (rs[i] == r'話' || rs[i] == r'は')) {
            return true
        }
    }
    return false
}

func matchesWordNumber(s: String, word: String): Bool {
    // ^word\s+\d+ 忽略大小写
    if (s.size <= word.size) {
        return false
    }
    let head = s[0..word.size]
    if (head.toAsciiLower() != word.toAsciiLower()) {
        return false
    }
    let rest = s[word.size..s.size].toRuneArray()
    if (rest.size == 0 || rest[0] != r' ') {
        return false
    }
    var i = 1
    while (i < rest.size && rest[i] == r' ') {
        i += 1
    }
    return i < rest.size && isAsciiDigitRune(rest[i])
}

// 章节感知策略
func splitChapterAware(text: Array<Rune>, maxLength: Int64, ctx: StrategyCtx): ArrayList<String> {
    let full = runesToStringText(text)
    let lines = splitLinesText(full)
    let boundaries = ArrayList<Int64>()
    for (i in 0..lines.size) {
        if (isChapterHeading(lines[i])) {
            boundaries.add(Int64(i))
        }
    }
    if (boundaries.size <= 1) {
        return splitHybrid(text, maxLength, ctx)
    }
    let result = ArrayList<String>()
    for (idx in 0..boundaries.size) {
        let startLine = boundaries[idx]
        let endLine = if (idx + 1 < boundaries.size) { boundaries[idx + 1] } else { Int64(lines.size) }
        let chapterText = joinLinesRange(lines, startLine, endLine).trimAsciiAndCjkSpace()
        if (chapterText.size == 0) {
            continue
        }
        if (chapterText.toRuneArray().size <= maxLength) {
            result.add(chapterText)
        } else {
            let sub = splitHybrid(chapterText.toRuneArray(), maxLength, ctx)
            for (s in sub) {
                result.add(s)
            }
        }
    }
    return result
}

// ================================ 主分段器 ================================

public class TextSegmenter {
    public static let DEFAULT_MIN_LENGTH: Int64 = 100
    public static let DEFAULT_SEPARATOR = "\n"

    private let punctuations: ArrayList<String>
    private var minLength: Int64
    private let separator: String
    private var strategy: SplitStrategy
    private let whitelistChars: HashSet<Rune>
    private let oovPlaceholder: String
    private let controlPlaceholder: String
    private let stripOov: Bool
    private let stripControl: Bool

    public init(punctuations!: Option<ArrayList<String>> = None,
        minSegmentLength!: Int64 = TextSegmenter.DEFAULT_MIN_LENGTH,
        separator!: String = TextSegmenter.DEFAULT_SEPARATOR,
        strategy!: SplitStrategy = SplitStrategy.Hybrid,
        whitelistChars!: Option<HashSet<Rune>> = None,
        oovPlaceholder!: String = DEFAULT_OOV_PLACEHOLDER,
        controlPlaceholder!: String = DEFAULT_CONTROL_PLACEHOLDER,
        stripOov!: Bool = false,
        stripControl!: Bool = true) {
        match (punctuations) {
            case Some(ps) => this.punctuations = ps
            case None =>
                this.punctuations = ArrayList<String>()
                for (p in DEFAULT_PUNCTUATIONS) {
                    this.punctuations.add(p)
                }
        }
        this.minLength = minSegmentLength
        this.separator = separator
        this.strategy = strategy
        match (whitelistChars) {
            case Some(w) => this.whitelistChars = w
            case None => this.whitelistChars = DEFAULT_WHITELIST_CHARS
        }
        this.oovPlaceholder = oovPlaceholder
        this.controlPlaceholder = controlPlaceholder
        this.stripOov = stripOov
        this.stripControl = stripControl
    }

    public func strategyValue(): SplitStrategy {
        this.strategy
    }

    public func setStrategy(s: SplitStrategy): Unit {
        this.strategy = s
    }

    public func setPunctuations(ps: ArrayList<String>): Unit {
        this.punctuations.clear()
        for (p in ps) {
            this.punctuations.add(p)
        }
    }

    public func setMinLength(n: Int64): Unit {
        this.minLength = n
    }

    // 判定一个字符是否为 OOV 字符
    public func isOovChar(r: Rune): Bool {
        if (this.whitelistChars.contains(r)) {
            return false
        }
        let c = UInt32(r)
        // 中日韩统一表意文字
        if (c >= 0x4e00u32 && c <= 0x9fffu32) {
            return false
        }
        // 平假名/片假名
        if (c >= 0x3040u32 && c <= 0x30ffu32) {
            return false
        }
        // 韩文
        if (c >= 0xac00u32 && c <= 0xd7afu32) {
            return false
        }
        // 扩展 A
        if (c >= 0x3400u32 && c <= 0x4dbfu32) {
            return false
        }
        // 兼容汉字
        if (c >= 0xf900u32 && c <= 0xfaffu32) {
            return false
        }
        // ASCII 字母数字 / 空白 / 标点
        if (isAsciiRune(r)) {
            if (isAsciiAlnumRune(r) || r == r' ' || r == r'\t' || r == r'\n' || r == r'\r') {
                return false
            }
            let rs = runeToStringText(r)
            for (p in this.punctuations) {
                if (p == rs) {
                    return false
                }
            }
            // Python: ch.isascii() and (isalnum/isspace/in punct) else 走 category 分支
            // ASCII 标点 category 为 P* → 非 OOV
            return false
        }
        // 其余：按 Unicode 类别 P/S/Z/N → 保留；否则 OOV
        if (isUnicodePsnRune(r)) {
            return false
        }
        return true
    }

    // 过滤控制字符和 OOV 字符
    public func sanitize(text: String): String {
        if (text.size == 0) {
            return text
        }
        let out = ArrayList<Rune>()
        for (r in text.toRuneArray()) {
            if (isControlRune(r)) {
                if (this.stripControl) {
                    continue
                }
                if (this.controlPlaceholder.size > 0) {
                    for (pr in this.controlPlaceholder.toRuneArray()) {
                        out.add(pr)
                    }
                }
                continue
            }
            if (this.isOovChar(r)) {
                if (this.stripOov) {
                    continue
                }
                if (this.oovPlaceholder.size > 0) {
                    for (pr in this.oovPlaceholder.toRuneArray()) {
                        out.add(pr)
                    }
                }
                continue
            }
            out.add(r)
        }
        if (out.size == 0) {
            return ""
        }
        return runesToStringText(out.toArray())
    }

    // 切分文本
    public func split(text: String, maxLength: Int64): ArrayList<String> {
        if (text.size == 0 || text.trimAsciiAndCjkSpace().size == 0) {
            return ArrayList<String>()
        }
        let sanitized = this.sanitize(text)
        let stripped = sanitized.trimAsciiAndCjkSpace()
        if (stripped.size == 0) {
            return ArrayList<String>()
        }
        let runes = stripped.toRuneArray()
        if (runes.size <= maxLength) {
            let out = ArrayList<String>()
            out.add(stripped)
            return out
        }
        let ctx = StrategyCtx(punctuations: Some(this.punctuations), minLength: this.minLength,
            separator: this.separator)
        let segments = match (this.strategy) {
            case SplitStrategy.Length => splitByLength(runes, maxLength, ctx)
            case SplitStrategy.Punctuation => splitByPunctuation(runes, maxLength, ctx)
            case SplitStrategy.Hybrid => splitHybrid(runes, maxLength, ctx)
            case SplitStrategy.ChapterAware => splitChapterAware(runes, maxLength, ctx)
        }
        return mergeShortSegments(segments, maxLength, this.minLength, separator: this.separator)
    }
}

// ================================ 文本工具 ================================

func runesToStringText(rs: Array<Rune>): String {
    var sb = StringBuilder()
    for (r in rs) {
        sb.append(r)
    }
    sb.toString()
}

func runeToStringText(r: Rune): String {
    var sb = StringBuilder()
    sb.append(r)
    sb.toString()
}

func runesSliceTrim(rs: Array<Rune>, from: Int64, until: Int64): Array<Rune> {
    var s = from
    var e = until
    while (s < e && isSpaceRune(rs[s])) {
        s += 1
    }
    while (e > s && isSpaceRune(rs[e - 1])) {
        e -= 1
    }
    if (e <= s) {
        return Array<Rune>()
    }
    return rs.toArray()[s..e]
}

func isSpaceRune(r: Rune): Bool {
    r == r' ' || r == r'\t' || r == r'\n' || r == r'\r' || r == r'\f' || r == r'\v' ||
        r == r'　' || UInt32(r) == 0x3000u32
}

func isAsciiRune(r: Rune): Bool {
    UInt32(r) < 0x80u32
}

func isAsciiDigitRune(r: Rune): Bool {
    r >= r'0' && r <= r'9'
}

func isAsciiAlnumRune(r: Rune): Bool {
    (r >= r'0' && r <= r'9') || (r >= r'a' && r <= r'z') || (r >= r'A' && r <= r'Z')
}

// Unicode 类别 P/S/Z/N 的实用近似（覆盖中文文本常见区间）
func isUnicodePsnRune(r: Rune): Bool {
    let c = UInt32(r)
    // 通用标点区
    if (c >= 0x2000u32 && c <= 0x206Fu32) {
        return true
    }
    // CJK 标点
    if (c >= 0x3000u32 && c <= 0x303Fu32) {
        return true
    }
    // 全角形式
    if (c >= 0xFF00u32 && c <= 0xFFEFu32) {
        return true
    }
    // 常用 ASCII 范围之外的拉丁标点扩展
    if (c >= 0x00A1u32 && c <= 0x00BFu32) {
        return true
    }
    // 货币与上下标
    if (c == 0x00A7u32 || c == 0x00B0u32 || c == 0x00B2u32 || c == 0x00B3u32 || c == 0x00B9u32) {
        return true
    }
    // 希腊/西里尔字母（可读文本，视作非 OOV）
    if (c >= 0x0370u32 && c <= 0x04FFu32) {
        return true
    }
    // 数字（全角数字等）
    if (c >= 0xFF10u32 && c <= 0xFF19u32) {
        return true
    }
    return false
}

// 按行切分（对齐 Python splitlines：\n \r\n \r 均为换行）
public func splitLinesText(text: String): ArrayList<String> {
    let lines = ArrayList<String>()
    var cur = StringBuilder()
    let rs = text.toRuneArray()
    var i = 0
    while (i < rs.size) {
        if (rs[i] == r'\r') {
            lines.add(cur.toString())
            cur = StringBuilder()
            if (i + 1 < rs.size && rs[i + 1] == r'\n') {
                i += 1
            }
        } else if (rs[i] == r'\n') {
            lines.add(cur.toString())
            cur = StringBuilder()
        } else {
            cur.append(rs[i])
        }
        i += 1
    }
    lines.add(cur.toString())
    return lines
}

func joinLinesRange(lines: ArrayList<String>, from: Int64, until: Int64): String {
    var sb = StringBuilder()
    var i = from
    while (i < until) {
        if (i > from) {
            sb.append("\n")
        }
        sb.append(lines[i])
        i += 1
    }
    sb.toString()
}

// strip() 的 rune 版（含全角空格）
public func trimSpaces(text: String): String {
    let rs = text.toRuneArray()
    var s = 0
    var e = rs.size
    while (s < e && isSpaceRune(rs[s])) {
        s += 1
    }
    while (e > s && isSpaceRune(rs[e - 1])) {
        e -= 1
    }
    if (e <= s) {
        return ""
    }
    return runesToStringText(rs.toArray()[s..e])
}

extend String {
    // 去 UTF-8 BOM
    public func trimAsciiAndCjkSpace(): String {
        trimSpaces(this)
    }
}
