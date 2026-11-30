package ppc_cli_kit

import std.collection.ArrayList

/*
 * 层级帮助渲染器。
 * 对齐 Python: typer --help 的输出结构（Usage / Arguments / Options / Commands
 * 四段、两空格缩进、列对齐；中文按显示宽度 2 对齐，对齐 rich 的列宽计算）。
 */

// ================================ 宽度工具 ================================

// 帮助文本目标宽度（对齐 Python rich/click 非 TTY 场景的 80 列默认值）
public const HELP_WIDTH: Int64 = 80

/*
 * 计算字符串的终端显示宽度：ASCII 记 1，CJK/全角区段记 2，其余记 1。
 * 对齐 Python rich 的 wcwidth 近似（仓颉 String.padEnd 按字节宽度，不适用于中文对齐）。
 */
public func displayWidth(s: String): Int64 {
    var w: Int64 = 0
    for (r in s.toRuneArray()) {
        let v = UInt32(r)
        w += runeDisplayWidth(v)
    }
    return w
}

// 单个 Unicode 码点的显示宽度
private func runeDisplayWidth(v: UInt32): Int64 {
    if (v < 0x80) {
        return 1 // ASCII
    }
    // CJK 统一表意文字与常见全角区段（近似 wcwidth 的宽字符判定）
    if (v >= 0x1100 && v <= 0x115F) {
        return 2 // 谚文兼容字母
    }
    if (v >= 0x2E80 && v <= 0xA4CF) {
        return 2 // CJK 部首补充 - 彝文
    }
    if (v >= 0xAC00 && v <= 0xD7A3) {
        return 2 // 谚文音节
    }
    if (v >= 0xF900 && v <= 0xFAFF) {
        return 2 // CJK 兼容表意
    }
    if (v >= 0xFE30 && v <= 0xFE4F) {
        return 2 // CJK 兼容形式
    }
    if (v >= 0xFF00 && v <= 0xFF60) {
        return 2 // 全角 ASCII
    }
    if (v >= 0xFFE0 && v <= 0xFFE6) {
        return 2 // 全角符号
    }
    if (v >= 0x20000 && v <= 0x3FFFD) {
        return 2 // CJK 扩展 B 及以后
    }
    return 1
}

/*
 * 右侧补空格至目标显示宽度（按 displayWidth 计算）。
 */
public func padDisplay(s: String, width: Int64): String {
    let cur = displayWidth(s)
    if (cur >= width) {
        return s
    }
    var sb = StringBuilder()
    sb.append(s)
    var i = cur
    while (i < width) {
        sb.append(" ")
        i += 1
    }
    return sb.toString()
}

// 生成 n 个空格的字符串
private func spaces(n: Int64): String {
    var sb = StringBuilder()
    var i: Int64 = 0
    while (i < n) {
        sb.append(" ")
        i += 1
    }
    return sb.toString()
}

// 去除行首空格（字节级；仅用于折行后的续行首部）
// 注意：多字节 UTF-8 字符若按字节切片会破坏编码——只在确认字节为
// ASCII 空格（0x20）时前进，切点必为合法边界。
private func trimLeadingSpace(s: String): String {
    let bytes = s.toArray()
    var start: Int64 = 0
    while (start < Int64(bytes.size) && bytes[start] == 0x20u8) {
        start += 1
    }
    if (start > 0) {
        return s[start..s.size]
    }
    return s
}

// 去除行尾空格（字节级；行尾空格不计入显示宽度）
// 注意：多字节 UTF-8 字符尾部若按字节切片会破坏编码——
// 只在确认字节为 ASCII 空格（0x20）时收缩，切点必为合法边界。
private func trimTrailingSpace(s: String): String {
    let bytes = s.toArray()
    var end = Int64(bytes.size)
    while (end > 0 && bytes[end - 1] == 0x20u8) {
        end -= 1
    }
    if (end < Int64(bytes.size)) {
        return s[0..end]
    }
    return s
}

/*
 * 按显示宽度将文本软折行为多段（对齐 Python rich 在 80 列终端的换行行为）。
 * 断行规则：
 *   - 整体不超宽时原样返回单段；空串返回 [""]；
 *   - 优先在空格处断行（断点空格剔除，续段行首空格剔除）；
 *   - 相邻宽字符（CJK/全角）之间可直接断行；
 *   - 无可行断点时按宽度硬切（ASCII 词组内部允许拆断）。
 */
public func wrapDisplay(s: String, width: Int64): Array<String> {
    if (s == "") {
        return [""]
    }
    var out = ArrayList<String>()
    var rest = s
    var guardCount: Int64 = 0
    while (rest != "") {
        guardCount += 1
        if (guardCount > 1000) {
            out.add(rest) // 防御性兜底：异常输入不至于死循环
            break
        }
        if (displayWidth(rest) <= width) {
            out.add(trimTrailingSpace(rest))
            break
        }
        // 扫描至首个超宽字符，途中记录最后一个可行断点（字节偏移）
        let runes = rest.toRuneArray()
        var w: Int64 = 0
        var bytePos: Int64 = 0
        var lastBreak: Int64 = -1
        var idx: Int64 = 0
        var prevWasSpace = false
        var overflow = false
        while (idx < runes.size) {
            let r = runes[idx]
            let rw = runeDisplayWidth(UInt32(r))
            if (w + rw > width && idx > 0 && r != r' ') {
                overflow = true
                break
            }
            let rBytes = r.toString().size
            if (r == r' ') {
                if (!prevWasSpace) {
                    lastBreak = bytePos // 断在空格串首（空格随断点剔除）
                }
                prevWasSpace = true
            } else {
                prevWasSpace = false
                if (rw >= 2) {
                    lastBreak = bytePos + rBytes // 宽字符后可断
                }
            }
            w += rw
            bytePos += rBytes
            idx += 1
        }
        if (!overflow) {
            // 扫描全程未触发非空格超宽（行尾空格不计宽）：整段作为一行
            out.add(trimTrailingSpace(rest))
            break
        }
        let cut = if (lastBreak > 0) {
            lastBreak
        } else {
            bytePos // 无断点：硬切在超宽字符处
        }
        out.add(rest[0..cut])
        rest = trimLeadingSpace(rest[cut..rest.size])
    }
    return out.toArray()
}

// ================================ 帮助渲染器 ================================

/*
 * 帮助渲染器：渲染根帮助、命令帮助与组帮助。
 */
public class HelpRenderer {
    private let registry: CommandRegistry // 用于枚举子命令
    private let progName: String // 程序名（usage 前缀）

    public init(registry!: CommandRegistry, progName!: String = PPC_PROG_NAME) {
        this.registry = registry
        this.progName = progName
    }

    /*
     * usage 行（不含 "Usage: " 前缀）：
     *   叶子命令: ppc convert [OPTIONS] INPUT [OUTPUT]
     *   命令组:   ppc dist [OPTIONS] COMMAND [ARGS]...
     */
    public static func usageLine(progName!: String, path!: String, spec!: CommandSpec): String {
        var s = progName
        if (path != "") {
            s = s + " " + path
        }
        s = s + " [OPTIONS]"
        for (p in spec.positionals) {
            match (p.arity) {
                case Required => s = s + " " + p.name
                case Optional => s = s + " [${p.name}]"
                case Variadic => s = s + " [${p.name}]..."
            }
        }
        if (spec.isGroup) {
            s = s + " COMMAND [ARGS]..."
        }
        return s
    }

    // 渲染根帮助（ppc --help）
    public func renderRoot(): String {
        return render(spec: registry.root(), path: "")
    }

    // 经注册表查找并渲染命令帮助；未找到返回 None（含别名解析）
    public func renderCommand(path!: String): ?String {
        match (registry.lookup(path: path)) {
            case Some(spec) =>
                match (registry.resolve(path: path)) {
                    case Some(real) => return Some(render(spec: spec, path: real))
                    case None => return None
                }
            case None => return None
        }
    }

    /*
     * 渲染单个命令的帮助文本：
     *   Usage: ...
     *   <缩进 2 空格的描述>
     *   Arguments: 位置参数表（如有）
     *   Options:   选项表（开关 + 带值选项 + -h/--help）
     *   Commands:  子命令表（组才有）
     */
    public func render(spec!: CommandSpec, path!: String): String {
        var sb = StringBuilder()
        sb.append("Usage: ${usageLine(progName: progName, path: path, spec: spec)}\n")
        // 描述段：longHelp 缺省回退 help
        var desc = spec.help
        if (spec.longHelp != "") {
            desc = spec.longHelp
        }
        if (desc != "") {
            sb.append("\n")
            for (line in desc.split("\n", removeEmpty: false)) {
                if (line == "") {
                    sb.append("\n")
                } else {
                    // 描述段同样按 80 列折行（对齐 rich 的段落换行）
                    for (seg in wrapDisplay(line, HELP_WIDTH - 2)) {
                        sb.append("  ${seg}\n")
                    }
                }
            }
        }
        // 位置参数表
        if (!spec.positionals.isEmpty()) {
            sb.append("\nArguments:\n")
            let rows = ArrayList<(String, String)>()
            for (p in spec.positionals) {
                var right = p.help
                match (p.arity) {
                    case Required => right = right + " [required]"
                    case Optional => ()
                    case Variadic => ()
                }
                match (p.defaultValue) {
                    case Some(d) => right = right + " [default: ${d}]"
                    case None => ()
                }
                rows.add((p.name, right))
            }
            appendTable(sb, rows)
        }
        // 选项表（开关 + 带值选项 + 内建 -h/--help）
        sb.append("\nOptions:\n")
        let optRows = ArrayList<(String, String)>()
        for (f in spec.flags) {
            optRows.add((flagLabel(f), decoratedFlagHelp(f)))
        }
        for (o in spec.options) {
            optRows.add((optionLabel(o), decoratedOptionHelp(o)))
        }
        optRows.add(("-h, --help", "显示此帮助信息并退出"))
        appendTable(sb, optRows)
        // 子命令表（仅组）
        if (spec.isGroup) {
            sb.append("\nCommands:\n")
            let cmdRows = ArrayList<(String, String)>()
            for (c in registry.visibleSubcommands(parent: path)) {
                cmdRows.add((c.name, firstHelpLine(c.help)))
            }
            appendTable(sb, cmdRows)
        }
        return sb.toString()
    }

    // 开关左列标签：-v, --verbose / --json / --strict / --no-strict（反义形式空格分隔）
    private func flagLabel(f: FlagSpec): String {
        var s = ""
        match (f.shortName) {
            case Some(sh) => s = "-${sh}, --${f.name}"
            case None => s = "--${f.name}"
        }
        match (f.negativeName) {
            case Some(neg) => s = s + " / --${neg}"
            case None => ()
        }
        return s
    }

    // 带值选项左列标签：-c, --concurrency INTEGER / --voice TEXT /
    // 带取值约束时展示选择集合（对齐 click.Choice 的 [a|b|c] 元变量）
    private func optionLabel(o: OptionSpec): String {
        var valuePart = o.valueName
        match (o.choices) {
            case Some(cs) =>
                var sb = StringBuilder()
                sb.append("[")
                for (k in 0..cs.size) {
                    if (k > 0) {
                        sb.append("|")
                    }
                    sb.append(cs[k])
                }
                sb.append("]")
                valuePart = sb.toString()
            case None => ()
        }
        match (o.shortName) {
            case Some(sh) => return "-${sh}, --${o.name} ${valuePart}"
            case None => return "--${o.name} ${valuePart}"
        }
    }

    // 开关右列文案：缺省为真的开关附加 [default: 正向名]（对齐 typer 展示）
    private func decoratedFlagHelp(f: FlagSpec): String {
        if (f.defaultValue) {
            return f.help + " [default: ${f.name}]"
        }
        return f.help
    }

    // 带值选项右列文案：有缺省值时附加 [default: v]（对齐 typer 展示）
    private func decoratedOptionHelp(o: OptionSpec): String {
        match (o.defaultValue) {
            case Some(d) => return o.help + " [default: ${d}]"
            case None => return o.help
        }
    }

    // 取帮助首行（子命令表内不换行）
    private func firstHelpLine(help: String): String {
        let parts = help.split("\n", removeEmpty: false)
        if (parts.size == 0) {
            return ""
        }
        return parts[0]
    }

    /*
     * 追加一张两列对齐表：左列右补空格至最大显示宽度 + 2，再接右列；
     * 右列超出剩余宽度时软折行，续行与首行右列起点对齐（对齐 rich 的表格换行）。
     */
    private func appendTable(sb: StringBuilder, rows: ArrayList<(String, String)>): Unit {
        var width: Int64 = 0
        for ((left, _) in rows) {
            let w = displayWidth(left)
            if (w > width) {
                width = w
            }
        }
        width += 2 // 列间距（对齐 click 两空格风格）
        let rightWidth = HELP_WIDTH - 2 - width // 右列可用显示宽度
        for ((left, right) in rows) {
            let segs = wrapDisplay(right, rightWidth)
            sb.append("  ${padDisplay(left, width)}${segs[0]}\n")
            for (k in 1..segs.size) {
                sb.append("${spaces(2 + width)}${segs[k]}\n")
            }
        }
    }
}
