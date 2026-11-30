package ppc_yaml

/*
 * YamlDocument —— 注释往返文档模型。
 *
 * 解析后保留全部原始行；setValue 只替换目标行中「值」的字节区间，
 * 键、缩进、间隔与注释（行尾/整行）逐字节保留 —— 空行同样原样保留。
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.math.floor

public class YamlDocument {
    private let rawLines = ArrayList<String>()
    private let parser: YamlParser
    private let rootValue: YamlValue
    private let locByPath = HashMap<String, ScalarLoc>()
    // 行号 -> 修改后的行文本
    private let modified = HashMap<Int64, String>()
    // 追加插入：在原某行之后插入新行（F-1 新键落盘）
    private let inserts = ArrayList<(Int64, String)>()
    // 路径 -> inserts 下标（同一新键重复 set 时原位更新）
    private let insertByPath = HashMap<String, Int64>()

    public init(text: String) {
        let rl = text.split("\n")
        for (i in 0..rl.size) {
            var l = rl[i]
            if (l.endsWith("\r")) {
                l = l[0..l.size - 1]
            }
            this.rawLines.add(l)
        }
        this.parser = YamlParser(text)
        this.rootValue = this.parser.parse()
        for (loc in this.parser.scalarLocs()) {
            this.locByPath.add(loc.path, loc)
        }
    }

    public func root(): YamlValue {
        return this.rootValue
    }

    // 修改指定路径的标量值；成功返回 true（路径不存在或非标量行返回 false）
    public func setValue(path: String, value: YamlValue): Bool {
        match (this.locByPath.get(path)) {
            case Some(loc) =>
                this.applyScalar(loc, value)
                return true
            case None =>
                // F-1：本会话内 appendValue 过的新键 → 原位更新插入行
                match (this.insertByPath.get(path)) {
                    case Some(idx) =>
                        let (after, _) = this.inserts[idx]
                        this.inserts[idx] = (after, rebuildInsertLine(path, value))
                        return true
                    case None => return false
                }
        }
    }

    /// F-1：追加新键（路径不存在时）。
    /// 父段存在 → 按父段缩进追加到段尾；部分祖先缺失 → 在最深现存祖先段尾补链；
    /// 顶级新段 → 文件末尾追加整链。返回 true 表示已安排插入。
    public func appendValue(path: String, value: YamlValue): Bool {
        if (this.setValue(path, value)) {
            return true
        }
        let segs = path.split(".")
        let key = segs[segs.size - 1]
        let parentSegs = segs[0..segs.size - 1]
        let parentPath = stringJoin(parentSegs, ".")
        let childIndent = 2 * parentSegs.size
        var found = -1
        for (d in 0..parentSegs.size + 1) {
            if (chainHeadersOk(parentSegs, d)) {
                found = d
            } else {
                break
            }
        }
        if (found >= parentSegs.size) {
            // 完整父链存在 → 段尾追加
            let anchor = parentBlockEnd(parentPath, parentSegs)
            let line = indentSpaces(childIndent) + key + ": " + renderScalar(value)
            this.insertByPath.add(path, Int64(this.inserts.size))
            this.inserts.add((anchor, line))
            return true
        }
        if (found <= 0) {
            // 顶级都缺 → 文件末尾追加整链
            this.ensureLastLineTerminated()
            for (i in 0..parentSegs.size) {
                let line = indentSpaces(2 * i) + parentSegs[i] + ":"
                if (i == 0) {
                    this.inserts.add((lastContentLine(), line))
                } else {
                    this.inserts.add((anchorLineOfLastInsert(), line))
                }
            }
            let last = indentSpaces(2 * parentSegs.size) + key + ": " + renderScalar(value)
            this.inserts.add((anchorLineOfLastInsert(), last))
            this.insertByPath.add(path, Int64(this.inserts.size - 1))
            return true
        }
        // 部分祖先存在：在 found 级祖先段尾补缺失链
        var anchor = parentBlockEnd(stringJoin(parentSegs[0..found], "."), parentSegs[0..found])
        for (i in found..parentSegs.size) {
            let line = indentSpaces(2 * i) + parentSegs[i] + ":"
            this.inserts.add((anchor, line))
            anchor = anchorLineOfLastInsert()
        }
        let last = indentSpaces(childIndent) + key + ": " + renderScalar(value)
        this.inserts.add((anchor, last))
        this.insertByPath.add(path, Int64(this.inserts.size - 1))
        return true
    }

    private func applyScalar(loc: ScalarLoc, value: YamlValue): Unit {
        let rendered = renderScalar(value)
        let raw = this.rawLines[loc.lineNo - 1]
        let b = raw.toArray()
        let prefix = String.fromUtf8(sliceBytes(b, 0, loc.valueStart))
        let suffix = String.fromUtf8(sliceBytes(b, loc.valueEnd, b.size))
        this.modified.add(loc.lineNo, prefix + rendered + suffix)
    }

    // 输出全文：未修改行原样，修改行仅值区间变化；追加行按锚点插入。
    // 换行语义与原实现一致：仅在行间补 \n（末行是 split 空串工件时不重复补），
    // 保证「无修改 → 逐字节往返」。
    public func toText(): String {
        let sb = StringBuilder()
        for (i in 0..this.rawLines.size) {
            let lineNo = i + 1
            let line = this.lineAt(lineNo, this.rawLines[i])
            sb.append(line)
            if (i + 1 < this.rawLines.size) {
                sb.append("\n")
            }
            for (ins in this.inserts) {
                if (ins[0] == lineNo) {
                    sb.append(ins[1])
                    sb.append("\n")
                }
            }
        }
        return sb.toString()
    }

    // 追加锚定在末行时，确保末行以换行结束（避免插入行与末行粘连）
    private func ensureLastLineTerminated(): Unit {
        let n = this.rawLines.size
        if (n == 0) {
            return
        }
        let last = this.lineAt(Int64(n), this.rawLines[n - 1])
        if (last.size > 0) {
            this.modified.add(Int64(n), last + "\n")
        }
    }

    private func lineAt(lineNo: Int64, original: String): String {
        match (this.modified.get(lineNo)) {
            case Some(m) => m
            case None => original
        }
    }

    // ---------------- F-1 辅助 ----------------

    // 重建某新键的插入行（同键重复 set 时用）
    private func rebuildInsertLine(path: String, value: YamlValue): String {
        let segs = path.split(".")
        let key = segs[segs.size - 1]
        let childIndent = 2 * (segs.size - 1)
        return indentSpaces(childIndent) + key + ": " + renderScalar(value)
    }

    // 检查前 d 级祖先链的表头是否都存在（parentSegs[0..d)）
    private func chainHeadersOk(parentSegs: Array<String>, d: Int64): Bool {
        if (d == 0) {
            return true
        }
        for (i in 0..d) {
            if (findHeaderLine(parentSegs[i], 2 * i).isNone()) {
                return false
            }
        }
        return true
    }

    // 在原文中扫描表头行：缩进精确匹配且键名后紧跟冒号（1-based 行号）
    private func findHeaderLine(key: String, indent: Int64): Option<Int64> {
        for (i in 0..this.rawLines.size) {
            let raw = this.lineAt(i + 1, this.rawLines[i])
            let rs = raw.toRuneArray()
            var spaces = 0
            while (spaces < rs.size && rs[spaces] == r' ') {
                spaces += 1
            }
            if (Int64(spaces) != indent) {
                continue
            }
            let rest = raw[indent..raw.size]
            if (!rest.startsWith(key + ":")) {
                continue
            }
            let after = rest[key.size + 1..rest.size]
            let t = after.trimAscii()
            if (t.size == 0 || t.startsWith("#")) {
                return Some(i + 1)
            }
        }
        return None
    }

    // 父段内容末行（其名下最后一个标量行；无标量则表头行本身）。1-based。
    private func parentBlockEnd(parentPath: String, parentSegs: Array<String>): Int64 {
        var last = 0
        if (parentSegs.size > 0) {
            match (findHeaderLine(parentSegs[parentSegs.size - 1], 2 * (parentSegs.size - 1))) {
                case Some(h) => last = h
                case None => last = 0
            }
        }
        let prefix = if (parentPath.isEmpty()) { "" } else { parentPath + "." }
        for ((p, loc) in this.locByPath) {
            if (prefix.isEmpty() || p.startsWith(prefix)) {
                if (loc.lineNo > last) {
                    last = loc.lineNo
                }
            }
        }
        return last
    }

    // 最后一个有内容的行号
    private func lastContentLine(): Int64 {
        return Int64(this.rawLines.size)
    }

    // 最近一次插入行的锚点（链式追加时紧跟上一步）
    private func anchorLineOfLastInsert(): Int64 {
        if (this.inserts.size == 0) {
            return lastContentLine()
        }
        return this.inserts[this.inserts.size - 1][0]
    }
}

// 缩进空格串
func indentSpaces(n: Int64): String {
    var sb = StringBuilder()
    for (_ in 0..n) {
        sb.append(r' ')
    }
    sb.toString()
}

// 用分隔符连接字符串数组
func stringJoin(parts: Array<String>, sep: String): String {
    let sb = StringBuilder()
    for (i in 0..parts.size) {
        if (i > 0) {
            sb.append(sep)
        }
        sb.append(parts[i])
    }
    sb.toString()
}

// 标量渲染（改值写回用；供 ppc_config 渲染兜底复用）
public func renderScalar(v: YamlValue): String {
    match (v) {
        case YInt(n) => "${n}"
        case YFloat(f) => renderFloat(f)
        case YBool(b) => if (b) { "true" } else { "false" }
        case YNull => "null"
        case YStr(s) => if (needsQuote(s)) { "'" + s.replace("'", "''") + "'" } else { s }
        case _ => throw IllegalArgumentException("仅支持改写标量值")
    }
}

func renderFloat(f: Float64): String {
    let fl = floor(f)
    if (f == fl && f >= -1000000000000000.0 && f <= 1000000000000000.0) {
        return "${Int64(f)}.0"
    }
    return "${f}"
}

// 裸字符串是否需要加引号（避免被重新解析为其他类型或含结构字符）
func needsQuote(s: String): Bool {
    if (s.size == 0) {
        return true
    }
    let runes = s.toRuneArray()
    let first = runes[0]
    // 首字符为 YAML 结构字符
    if (first == r'&' || first == r'*' || first == r'!' || first == r'|' || first == r'>' ||
        first == r'%' || first == r'@' || first == r'`' || first == r'\'' || first == r'"' ||
        first == r'{' || first == r'}' || first == r'[' || first == r']' || first == r'#' ||
        first == r',' || first == r'-' || first == r'?' || first == r':' ||
        first == r' ' || first == r'\t') {
        return true
    }
    // 末字符空白
    let last = runes[runes.size - 1]
    if (last == r' ' || last == r'\t') {
        return true
    }
    // 会重新解析为 null/bool/数字的串
    if (s == "~" || s == "null" || s == "Null" || s == "NULL" ||
        s == "true" || s == "True" || s == "TRUE" || s == "false" || s == "False" || s == "FALSE") {
        return true
    }
    if (parsesAsNumber(s)) {
        return true
    }
    // 含 ": " 或 " #"
    if (s.contains(": ") || s.contains(" #") || s.endsWith(":")) {
        return true
    }
    return false
}

func parsesAsNumber(s: String): Bool {
    var numeric = false
    match (parseIntStrict(s)) {
        case Some(_) => numeric = true
        case None => ()
    }
    if (!numeric) {
        match (parseFloatStrict(s)) {
            case Some(_) => numeric = true
            case None => ()
        }
    }
    return numeric
}
