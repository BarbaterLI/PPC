package ppc_yaml

/*
 * ppc_yaml —— PPC 所需 YAML 子集的解析与注释往返（P0-3 原型）。
 *
 * 支持范围（与重写计划第 9 章一致）：
 *   二级缩进映射、块列表、行内列表、字符串（带引号与裸露）、整数、浮点、
 *   布尔、空值、整行与行尾注释、空行保留。
 * 显式拒绝（报错引导）：
 *   锚点与别名、多文档流、复杂流式嵌套、制表符缩进、块标量（| >）。
 */

import std.collection.ArrayList
import std.collection.HashMap

// ---------------- 值模型 ----------------

public enum YamlValue {
    | YMap(ArrayList<(String, YamlValue)>) // 保序映射
    | YSeq(ArrayList<YamlValue>)
    | YStr(String)
    | YInt(Int64)
    | YFloat(Float64)
    | YBool(Bool)
    | YNull
}

// 映射取值
public func mapGet(v: YamlValue, key: String): ?YamlValue {
    match (v) {
        case YMap(pairs) =>
            for ((k, x) in pairs) {
                if (k == key) {
                    return Some(x)
                }
            }
            return None
        case _ => return None
    }
}

public func seqSize(v: YamlValue): Int64 {
    match (v) {
        case YSeq(items) => items.size
        case _ => 0
    }
}

// ---------------- 异常 ----------------

public class YamlParseException <: Exception {
    public let lineNo: Int64
    public init(lineNo: Int64, msg: String) {
        super("line ${lineNo}: ${msg}")
        this.lineNo = lineNo
    }
}

// ---------------- 行模型 ----------------

class YLine {
    let no: Int64 // 行号（1 起）
    let raw: String // 原始行（不含换行）
    let indent: Int64 // 内容缩进（空格数）
    let content: String // 去缩进后的内容
    let blank: Bool // 空白行
    let comment: Bool // 整行注释

    init(no: Int64, raw: String) {
        this.no = no
        this.raw = raw
        let b = raw.toArray()
        var i = 0
        while (i < b.size && b[i] == 0x20u8) {
            i += 1
        }
        // 制表符缩进显式拒绝
        var j = i
        while (j < b.size && (b[j] == 0x09u8 || b[j] == 0x20u8)) {
            if (b[j] == 0x09u8) {
                throw YamlParseException(no, "制表符缩进不支持，请改用空格")
            }
            j += 1
        }
        this.indent = i
        let rest = String.fromUtf8(sliceBytes(b, i, b.size))
        this.content = rest
        this.blank = rest.trimAscii().size == 0
        this.comment = rest.size > 0 && rest.toRuneArray()[0] == r'#'
    }
}

// ---------------- 标量位置（供注释往返改值） ----------------

public class ScalarLoc {
    public let lineNo: Int64
    public let valueStart: Int64 // 值（含引号）在原始行中的字节偏移
    public let valueEnd: Int64 // 值结束（不含）字节偏移
    public let commentStart: Int64 // 注释 '#' 绝对偏移；无注释为 -1
    public let path: String

    public init(lineNo: Int64, valueStart: Int64, valueEnd: Int64, commentStart: Int64, path: String) {
        this.lineNo = lineNo
        this.valueStart = valueStart
        this.valueEnd = valueEnd
        this.commentStart = commentStart
        this.path = path
    }
}

// ---------------- 解析器 ----------------

public class YamlParser {
    private let lines = ArrayList<YLine>()
    private let scalars = ArrayList<ScalarLoc>()
    private var rootOpt: ?YamlValue = None

    public init(text: String) {
        let rawLines = text.split("\n")
        for (i in 0..rawLines.size) {
            var rl = rawLines[i]
            if (rl.endsWith("\r")) {
                rl = rl[0..rl.size - 1]
            }
            this.lines.add(YLine(i + 1, rl))
        }
    }

    public func parse(): YamlValue {
        if (let Some(v) <- this.rootOpt) {
            return v
        }
        // 多文档流拒绝
        for (l in this.lines) {
            if (!l.blank && !l.comment && l.indent == 0 &&
                (l.content == "---" || l.content == "..." || l.content.startsWith("--- "))) {
                throw YamlParseException(l.no, "多文档流不支持（--- / ...）")
            }
        }
        let (v, next) = this.parseBlock(0, -1, "")
        var i = next
        while (i < this.lines.size) {
            let l = this.lines[i]
            if (!l.blank && !l.comment) {
                throw YamlParseException(l.no, "意外的多余内容（缩进层级错乱）")
            }
            i += 1
        }
        this.rootOpt = Some(v)
        return v
    }

    // 所有标量位置（改值用）
    public func scalarLocs(): ArrayList<ScalarLoc> {
        return this.scalars
    }

    // ---------------- 块解析 ----------------

    private func nextContent(from: Int64): Int64 {
        var i = from
        while (i < this.lines.size) {
            let l = this.lines[i]
            if (!l.blank && !l.comment) {
                return i
            }
            i += 1
        }
        return this.lines.size
    }

    // 解析缩进 > parentIndent 的块。
    // sameIndentSeq=true 时，与 parentIndent 等缩进的块序列也归属本块
    //（YAML 惯例：键的同缩进序列，如 "user_agents:" 下直接顶格的 "- x"）。
    private func parseBlock(from: Int64, parentIndent: Int64, pathPrefix: String,
        sameIndentSeq!: Bool = false): (YamlValue, Int64) {
        let i = this.nextContent(from)
        if (i >= this.lines.size) {
            return (YNull, this.lines.size)
        }
        let l = this.lines[i]
        if (l.indent <= parentIndent) {
            if (l.indent == parentIndent && sameIndentSeq && this.isSeqItem(l)) {
                return this.parseSeq(i, l.indent, pathPrefix)
            }
            return (YNull, i)
        }
        if (this.isSeqItem(l)) {
            return this.parseSeq(i, l.indent, pathPrefix)
        }
        return this.parseMap(i, l.indent, None, pathPrefix)
    }

    private func isSeqItem(l: YLine): Bool {
        return l.content == "-" || l.content.startsWith("- ")
    }

    private func joinPath(prefix: String, key: String): String {
        if (prefix.size == 0) {
            return key
        }
        return "${prefix}.${key}"
    }

    // 解析映射块。
    // firstRest：Some(rest) 表示首行是 "- key: value" 形态（rest 为短横线后的原文），
    //            其余键值行缩进为 dashIndent+2。
    private func parseMap(from: Int64, indent: Int64, firstRest: ?String, pathPrefix: String): (YamlValue, Int64) {
        let pairs = ArrayList<(String, YamlValue)>()
        let seen = HashMap<String, Bool>()
        var i = from
        var firstPending = firstRest
        while (i < this.lines.size) {
            var content = ""
            var lineNo = 0
            var rawLine = ""
            var baseOff = 0 // content 在原始行中的字节偏移
            match (firstPending) {
                case Some(rest) =>
                    let l = this.lines[i]
                    content = rest
                    lineNo = l.no
                    rawLine = l.raw
                    baseOff = l.indent + 2
                    firstPending = None
                    i += 1
                case None =>
                    let l = this.lines[i]
                    if (l.blank || l.comment) {
                        i += 1
                        continue
                    }
                    if (l.indent < indent) {
                        break
                    }
                    if (l.indent > indent) {
                        throw YamlParseException(l.no, "缩进层级错乱（期望 ${indent}，实际 ${l.indent}）")
                    }
                    if (this.isSeqItem(l)) {
                        break
                    }
                    content = l.content
                    lineNo = l.no
                    rawLine = l.raw
                    baseOff = l.indent
                    i += 1
            }
            if (content.size == 0) {
                continue
            }
            // 锚点/别名拒绝
            if (content.startsWith("&") || content.startsWith("*") || content.startsWith("<<:")) {
                throw YamlParseException(lineNo, "锚点与别名不支持")
            }
            let (key, colonOff, rest) = this.splitKey(content, lineNo)
            if (seen.contains(key)) {
                throw YamlParseException(lineNo, "重复键：${key}")
            }
            seen.add(key, true)
            let restTrim = rest.trimAscii()
            let fullPath = this.joinPath(pathPrefix, key)
            if (restTrim.size == 0) {
                // 值为空：向下看嵌套块（同缩进序列也归属此键）
                let (v, next) = this.parseBlock(i, indent, fullPath, sameIndentSeq: true)
                pairs.add((key, v))
                i = next
            } else {
                // 行内标量 / 空流式集合
                let valueStart = baseOff + colonOff + 1
                let (v, loc) = this.parseInlineScalar(rest, lineNo, rawLine, valueStart, fullPath)
                pairs.add((key, v))
                if (loc.lineNo >= 0) {
                    this.scalars.add(loc)
                }
            }
        }
        return (YMap(pairs), i)
    }

    // 解析 "key: rest"：找首个引号外、后随空格或行尾的冒号
    private func splitKey(content: String, lineNo: Int64): (String, Int64, String) {
        let runes = content.toRuneArray()
        var inS = false
        var inD = false
        var ci = 0
        for (i in 0..runes.size) {
            let r = runes[i]
            if (inS) {
                if (r == r'\'') {
                    inS = false
                }
            } else if (inD) {
                if (r == r'"') {
                    inD = false
                }
            } else {
                if (r == r'\'') {
                    inS = true
                } else if (r == r'"') {
                    inD = true
                } else if (r == r':') {
                    let isEnd = (i + 1 >= runes.size)
                    if (isEnd || runes[i + 1] == r' ') {
                        let key = runesToString(runes.slice(0, i))
                        let restOff = if (isEnd) { content.size } else { ci + 2 }
                        return (key, ci, content[restOff..content.size])
                    }
                }
            }
            ci += runeLen(r)
        }
        throw YamlParseException(lineNo, "缺少键值分隔符（key: value）")
    }

    // 解析序列块
    private func parseSeq(from: Int64, indent: Int64, pathPrefix: String): (YamlValue, Int64) {
        let items = ArrayList<YamlValue>()
        var i = from
        while (i < this.lines.size) {
            let l = this.lines[i]
            if (l.blank || l.comment) {
                i += 1
                continue
            }
            if (l.indent != indent || !this.isSeqItem(l)) {
                break
            }
            let itemPath = "${pathPrefix}[${items.size}]"
            if (l.content == "-") {
                let (v, next) = this.parseBlock(i + 1, indent, itemPath)
                items.add(v)
                i = next
            } else {
                let rest = l.content[2..l.content.size]
                let restTrim = rest.trimAscii()
                if (restTrim.size == 0) {
                    let (v, next) = this.parseBlock(i + 1, indent, itemPath)
                    items.add(v)
                    i = next
                } else if (this.looksLikeKeyedLine(restTrim)) {
                    // 列表项为映射：首键在短横线行，后续键缩进 = 短横线列 + 2
                    let (v, next) = this.parseMap(i, indent + 2, Some(rest), itemPath)
                    items.add(v)
                    i = next
                } else {
                    let (v, loc) = this.parseInlineScalar(rest, l.no, l.raw, l.indent + 2, itemPath)
                    items.add(v)
                    if (loc.lineNo >= 0) {
                        this.scalars.add(loc)
                    }
                    i += 1
                }
            }
        }
        return (YSeq(items), i)
    }

    private func looksLikeKeyedLine(s: String): Bool {
        let runes = s.toRuneArray()
        var inS = false
        var inD = false
        for (i in 0..runes.size) {
            let r = runes[i]
            if (inS) {
                if (r == r'\'') {
                    inS = false
                }
            } else if (inD) {
                if (r == r'"') {
                    inD = false
                }
            } else {
                if (r == r'\'') {
                    inS = true
                } else if (r == r'"') {
                    inD = true
                } else if (r == r':') {
                    if (i + 1 >= runes.size) {
                        return true
                    }
                    if (runes[i + 1] == r' ') {
                        return true
                    }
                }
            }
        }
        return false
    }

    // ---------------- 行内标量 ----------------

    private func parseInlineScalar(rest: String, lineNo: Int64, rawLine: String, valueStart: Int64,
        fullPath: String): (YamlValue, ScalarLoc) {
        let (valPart, commentIdx) = this.stripComment(rest)
        let valTrim = valPart.trimAscii()
        if (valTrim.size == 0) {
            return (YNull, ScalarLoc(-1, 0, 0, -1, ""))
        }
        // 流式集合：仅支持空 [] / {}
        if (valTrim.startsWith("[") || valTrim.startsWith("{")) {
            if (valTrim == "[]" || valTrim == "{}") {
                let v = if (valTrim == "[]") {
                    YSeq(ArrayList<YamlValue>())
                } else {
                    YMap(ArrayList<(String, YamlValue)>())
                }
                return (v, ScalarLoc(-1, 0, 0, -1, ""))
            }
            throw YamlParseException(lineNo, "复杂流式嵌套不支持（仅支持空 [] 与 {}）")
        }
        // 块标量拒绝
        if (valTrim.startsWith("|") || valTrim.startsWith(">")) {
            throw YamlParseException(lineNo, "块标量（| >）不支持")
        }
        let v = this.parseScalarValue(valTrim, lineNo)
        // 定位：真实值起点（跳过前导空格），终点 = 起点 + 去尾空白后的字节长
        let rawB = rawLine.toArray()
        var vs = valueStart
        while (vs < rawB.size && rawB[vs] == 0x20u8) {
            vs += 1
        }
        let ve = vs + valTrim.toArray().size
        var cs = -1
        if (commentIdx >= 0) {
            cs = valueStart + commentIdx
        }
        return (v, ScalarLoc(lineNo, vs, ve, cs, fullPath))
    }

    // 去行尾注释：返回 (值部分, 注释相对 rest 的字节偏移或 -1)
    private func stripComment(rest: String): (String, Int64) {
        let runes = rest.toRuneArray()
        var inS = false
        var inD = false
        var ci = 0
        for (i in 0..runes.size) {
            let r = runes[i]
            if (inS) {
                if (r == r'\'') {
                    inS = false
                }
            } else if (inD) {
                if (r == r'"') {
                    inD = false
                }
            } else {
                if (r == r'\'') {
                    inS = true
                } else if (r == r'"') {
                    inD = true
                } else if (r == r'#') {
                    if (i == 0 || runes[i - 1] == r' ' || runes[i - 1] == r'\t') {
                        return (rest[0..ci], ci)
                    }
                }
            }
            ci += runeLen(r)
        }
        return (rest, -1)
    }

    private func parseScalarValue(s: String, lineNo: Int64): YamlValue {
        let runes = s.toRuneArray()
        if (s.size >= 2 && runes[0] == r'\'') {
            if (!s.endsWith("'")) {
                throw YamlParseException(lineNo, "未闭合的单引号")
            }
            let inner = s[1..s.size - 1]
            return YStr(inner.replace("''", "'"))
        }
        if (s.size >= 2 && runes[0] == r'"') {
            if (!s.endsWith("\"")) {
                throw YamlParseException(lineNo, "未闭合的双引号")
            }
            let inner = s[1..s.size - 1]
            return YStr(unescapeDouble(inner))
        }
        if (runes.size > 0 && (runes[0] == r'&' || runes[0] == r'*')) {
            throw YamlParseException(lineNo, "锚点与别名不支持")
        }
        if (s.startsWith("!!")) {
            throw YamlParseException(lineNo, "标签（!!type）不支持")
        }
        if (s == "~" || s == "null" || s == "Null" || s == "NULL") {
            return YNull
        }
        if (s == "true" || s == "True" || s == "TRUE") {
            return YBool(true)
        }
        if (s == "false" || s == "False" || s == "FALSE") {
            return YBool(false)
        }
        match (parseIntStrict(s)) {
            case Some(n) => return YInt(n)
            case None => ()
        }
        match (parseFloatStrict(s)) {
            case Some(f) => return YFloat(f)
            case None => ()
        }
        return YStr(s)
    }
}

// ---------------- 标量词法工具 ----------------

func runeLen(r: Rune): Int64 {
    let u = UInt32(r)
    if (u < 0x80u32) {
        return 1
    }
    if (u < 0x800u32) {
        return 2
    }
    if (u < 0x10000u32) {
        return 3
    }
    return 4
}

func runesToString(rs: Array<Rune>): String {
    let sb = StringBuilder()
    for (r in rs) {
        sb.append(r)
    }
    return sb.toString()
}

func sliceBytes(b: Array<UInt8>, start: Int64, end: Int64): Array<UInt8> {
    let n = if (end > b.size) { b.size } else { end }
    let out = Array<UInt8>(n - start, repeat: 0u8)
    var i = start
    while (i < n) {
        out[i - start] = b[i]
        i += 1
    }
    return out
}

func parseIntStrict(s: String): ?Int64 {
    if (s.size == 0) {
        return None
    }
    let runes = s.toRuneArray()
    var i = 0
    if (runes[0] == r'+' || runes[0] == r'-') {
        i = 1
    }
    if (i >= runes.size) {
        return None
    }
    var v = 0
    while (i < runes.size) {
        if (runes[i] < r'0' || runes[i] > r'9') {
            return None
        }
        v = v * 10 + Int64(UInt32(runes[i]) - UInt32(r'0'))
        i += 1
    }
    if (runes[0] == r'-') {
        return Some(-v)
    }
    return Some(v)
}

// 形如 [-]dd[.dd][e[+-]dd]；须含小数点或指数（纯整数不判为浮点）
func parseFloatStrict(s: String): ?Float64 {
    let runes = s.toRuneArray()
    if (runes.size == 0) {
        return None
    }
    var i = 0
    if (runes[0] == r'+' || runes[0] == r'-') {
        i = 1
    }
    var sawDigit = false
    var sawDot = false
    var sawExp = false
    var mantDigits = false
    while (i < runes.size) {
        let r = runes[i]
        if (r >= r'0' && r <= r'9') {
            sawDigit = true
            mantDigits = true
            i += 1
        } else if (r == r'.' && !sawDot && !sawExp) {
            sawDot = true
            i += 1
        } else if ((r == r'e' || r == r'E') && mantDigits && !sawExp) {
            sawExp = true
            mantDigits = false
            i += 1
            if (i < runes.size && (runes[i] == r'+' || runes[i] == r'-')) {
                i += 1
            }
        } else {
            return None
        }
    }
    if (!sawDigit || (!sawDot && !sawExp) || (sawExp && !mantDigits)) {
        return None
    }
    return Some(parseDecimal(s))
}

func parseDecimal(s: String): Float64 {
    let runes = s.toRuneArray()
    var i = 0
    var neg = false
    if (runes[0] == r'+') {
        i = 1
    } else if (runes[0] == r'-') {
        neg = true
        i = 1
    }
    var intPart = 0.0
    while (i < runes.size && runes[i] >= r'0' && runes[i] <= r'9') {
        intPart = intPart * 10.0 + Float64(UInt32(runes[i]) - UInt32(r'0'))
        i += 1
    }
    var frac = 0.0
    var fracScale = 0.1
    if (i < runes.size && runes[i] == r'.') {
        i += 1
        while (i < runes.size && runes[i] >= r'0' && runes[i] <= r'9') {
            frac += Float64(UInt32(runes[i]) - UInt32(r'0')) * fracScale
            fracScale *= 0.1
            i += 1
        }
    }
    var v = intPart + frac
    if (i < runes.size && (runes[i] == r'e' || runes[i] == r'E')) {
        i += 1
        var eneg = false
        if (i < runes.size && (runes[i] == r'+' || runes[i] == r'-')) {
            if (runes[i] == r'-') {
                eneg = true
            }
            i += 1
        }
        var e = 0
        while (i < runes.size && runes[i] >= r'0' && runes[i] <= r'9') {
            e = e * 10 + Int64(UInt32(runes[i]) - UInt32(r'0'))
            i += 1
        }
        var m = 1.0
        var k = 0
        while (k < e) {
            m *= 10.0
            k += 1
        }
        if (eneg) {
            v /= m
        } else {
            v *= m
        }
    }
    if (neg) {
        return -v
    }
    return v
}

func unescapeDouble(s: String): String {
    if (!s.contains("\\")) {
        return s
    }
    let sb = StringBuilder()
    let runes = s.toRuneArray()
    var i = 0
    while (i < runes.size) {
        if (runes[i] == r'\\' && i + 1 < runes.size) {
            let n = runes[i + 1]
            match (n) {
                case r'n' => sb.append(r'\n')
                case r't' => sb.append(r'\t')
                case r'r' => sb.append(r'\r')
                case r'"' => sb.append(r'"')
                case r'\\' => sb.append(r'\\')
                case r'0' => sb.append(r'\0')
                case _ =>
                    sb.append(runes[i])
                    sb.append(n)
            }
            i += 2
        } else {
            sb.append(runes[i])
            i += 1
        }
    }
    return sb.toString()
}

// 顶层便捷解析：文本 → YamlValue（失败抛异常；调用方自行 catch 回退）
public func parseYamlOrThrow(text: String): YamlValue {
    return YamlDocument(text).root()
}
