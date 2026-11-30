package ppc_ansi

/*
 * 原子 CLI 组件（M1 / T1.4）。
 *
 * 对齐 Python: src/cli/design/atoms.py。
 *  - Message：单行状态消息（level + 可选时间戳）
 *  - Panel：带标题卡片容器（边框 + 内边距）
 *  - Table：列对齐表格（CJK 显示宽度感知）
 *  - KeyValueList：键值清单
 * 每个 Atom 提供 toPlain()（纯文本）与 toAnsi()（终端渲染）双出口，
 * 由调用方按 isTty()/noColor() 选择（fallback 原则）。
 */

import std.collection.ArrayList
import std.time.DateTime

// ============================ Message ============================

public struct Message {
    public let level: String   // info | success | warning | error | detail
    public let text: String
    public let timestamp: Option<String>

    public init(level: String, text: String, timestamp!: Option<String> = None) {
        this.level = level
        this.text = text
        this.timestamp = timestamp
    }

    public func toPlain(): String {
        let icon = iconForLevel(level)
        var parts = ArrayList<String>()
        match (timestamp) {
            case Some(t) => parts.add(t)
            case None => ()
        }
        if (icon.size > 0) {
            parts.add(icon)
        }
        parts.add(text)
        joinWithSpace(parts)
    }

    public func toAnsi(): String {
        paint(toPlain(), level)
    }
}

func iconForLevel(level: String): String {
    let valid = ["info", "success", "warning", "error", "detail"]
    for (v in valid) {
        if (v == level) {
            return getIcon(level)
        }
    }
    ""
}

func joinWithSpace(parts: ArrayList<String>): String {
    var sb = StringBuilder()
    var first = true
    for (p in parts) {
        if (p.size == 0) {
            continue
        }
        if (!first) {
            sb.append(" ")
        }
        sb.append(p)
        first = false
    }
    sb.toString()
}

// ============================ Panel ============================

public struct Panel {
    public let title: Option<String>
    public let contentLines: ArrayList<String>
    public let style: String

    public init(title: Option<String>, content: String) {
        this.title = title
        this.contentLines = splitLines(content)
        this.style = "info"
    }

    public init(title: Option<String>, lines: ArrayList<String>, style!: String = "info") {
        this.title = title
        this.contentLines = lines
        this.style = style
    }

    // 纯文本面板：--- 标题 --- + 内容（对齐 Python Panel.to_plain）
    public func toPlain(): String {
        var lines = ArrayList<String>()
        match (title) {
            case Some(t) => lines.add("--- ${t} ---")
            case None => ()
        }
        for (l in contentLines) {
            lines.add(l)
        }
        joinLines(lines)
    }

    // ANSI 面板：圆角边框 + 标题嵌顶边 + sm/md 内边距（对齐 rich Panel 视觉）
    public func toAnsi(): String {
        let st = getStyle(style)
        let borderSt = getStyle("border")
        let rst = ANSI_RESET
        let padX = 2 // SPACING.md
        let padY = 1 // SPACING.sm/2 取整（行数对称）
        // 内容宽 = max(显示宽)
        var inner = 0
        for (l in contentLines) {
            let w = displayWidth(stripAnsiEscapes(l))
            if (w > inner) {
                inner = w
            }
        }
        var titleText = ""
        match (title) {
            case Some(t) => titleText = t
            case None => ()
        }
        let totalInner = inner + padX * 2
        let top = if (titleText.size > 0) {
            let t = " ${titleText} "
            let tW = displayWidth(titleText) + 2
            let dashes = totalInner - tW
            "${borderSt}╭${rst}${st}${t}${rst}${borderSt}${repeatChar("─", maxI64(dashes, 0))}${rst}${borderSt}╮${rst}"
        } else {
            "${borderSt}╭${repeatChar("─", totalInner)}╮${rst}"
        }
        var out = ArrayList<String>()
        out.add(top)
        var y = 0
        while (y < padY) {
            out.add("${borderSt}│${rst}${repeatChar(" ", totalInner)}${borderSt}│${rst}")
            y += 1
        }
        for (l in contentLines) {
            let visible = stripAnsiEscapes(l)
            let pad = maxI64(inner - displayWidth(visible), 0)
            out.add("${borderSt}│${rst}${repeatChar(" ", padX)}${l}${repeatChar(" ", pad + padX)}${borderSt}│${rst}")
        }
        y = 0
        while (y < padY) {
            out.add("${borderSt}│${rst}${repeatChar(" ", totalInner)}${borderSt}│${rst}")
            y += 1
        }
        out.add("${borderSt}╰${repeatChar("─", totalInner)}╯${rst}")
        joinLines(out)
    }
}

func splitLines(s: String): ArrayList<String> {
    let out = ArrayList<String>()
    let arr = s.split("\n", removeEmpty: false)
    for (i in 0..arr.size) {
        out.add(arr[i])
    }
    out
}

func joinLines(lines: ArrayList<String>): String {
    var sb = StringBuilder()
    var first = true
    for (l in lines) {
        if (!first) {
            sb.append("\n")
        }
        sb.append(l)
        first = false
    }
    sb.toString()
}

func repeatChar(ch: String, n: Int64): String {
    var sb = StringBuilder()
    var i = 0
    while (i < n) {
        sb.append(ch)
        i += 1
    }
    sb.toString()
}

func maxI64(a: Int64, b: Int64): Int64 {
    if (a > b) { a } else { b }
}

// 剥离 ANSI 转义序列（用于宽度计算前清洗）
public func stripAnsiEscapes(text: String): String {
    let rs = text.toRuneArray()
    let n = rs.size
    var sb = StringBuilder()
    var i = 0
    while (i < n) {
        if (rs[i] == r'\u{1b}' && i + 1 < n && rs[i + 1] == r'[') {
            // 跳过 CSI 序列到字母终结符
            var j = i + 2
            while (j < n) {
                let c = UInt32(rs[j])
                if ((c >= 0x40u32 && c <= 0x5Au32) || (c >= 0x61u32 && c <= 0x7Au32)) {
                    break
                }
                j += 1
            }
            i = j + 1
        } else {
            sb.append(rs[i])
            i += 1
        }
    }
    sb.toString()
}

// ============================ Table ============================

public struct Table {
    public let title: Option<String>
    public let headers: ArrayList<String>
    public let rows: ArrayList<ArrayList<String>>
    public let style: String

    public init(title: Option<String>, headers: ArrayList<String>) {
        this.title = title
        this.headers = headers
        this.rows = ArrayList<ArrayList<String>>()
        this.style = "info"
    }

    public func addRow(cells: ArrayList<String>): Unit {
        rows.add(cells)
    }

    // 列宽 = max(表头, 各行) 显示宽度
    func columnWidths(): ArrayList<Int64> {
        let widths = ArrayList<Int64>()
        for (i in 0..headers.size) {
            var w = displayWidth(stripAnsiEscapes(headers[i]))
            for (row in rows) {
                if (i < row.size) {
                    let cw = displayWidth(stripAnsiEscapes(row[i]))
                    if (cw > w) {
                        w = cw
                    }
                }
            }
            widths.add(w)
        }
        widths
    }

    public func toPlain(): String {
        var lines = ArrayList<String>()
        match (title) {
            case Some(t) => lines.add("--- ${t} ---")
            case None => ()
        }
        let widths = columnWidths()
        // 表头
        var headSb = StringBuilder()
        for (i in 0..headers.size) {
            if (i > 0) {
                headSb.append("  ")
            }
            headSb.append(padDisplay(headers[i], widths[i]))
        }
        lines.add(headSb.toString())
        // 分隔
        var sepSb = StringBuilder()
        for (i in 0..headers.size) {
            if (i > 0) {
                sepSb.append("  ")
            }
            sepSb.append(repeatChar("-", widths[i]))
        }
        lines.add(sepSb.toString())
        // 行
        for (row in rows) {
            var sb = StringBuilder()
            for (i in 0..headers.size) {
                if (i > 0) {
                    sb.append("  ")
                }
                let cell = if (i < row.size) { row[i] } else { "" }
                sb.append(padDisplay(cell, widths[i]))
            }
            lines.add(sb.toString())
        }
        joinLines(lines)
    }

    public func toAnsi(): String {
        var lines = ArrayList<String>()
        match (title) {
            case Some(t) => lines.add(paint(t, "accent"))
            case None => ()
        }
        let widths = columnWidths()
        var headSb = StringBuilder()
        for (i in 0..headers.size) {
            if (i > 0) {
                headSb.append("  ")
            }
            headSb.append(paint(padDisplay(headers[i], widths[i]), "muted"))
        }
        lines.add(headSb.toString())
        var sepSb = StringBuilder()
        for (i in 0..headers.size) {
            if (i > 0) {
                sepSb.append("  ")
            }
            sepSb.append(paint(repeatChar("─", widths[i]), "border"))
        }
        lines.add(sepSb.toString())
        for (row in rows) {
            var sb = StringBuilder()
            for (i in 0..headers.size) {
                if (i > 0) {
                    sb.append("  ")
                }
                let cell = if (i < row.size) { row[i] } else { "" }
                sb.append(padDisplay(cell, widths[i]))
            }
            lines.add(sb.toString())
        }
        joinLines(lines)
    }
}

// ============================ KeyValueList ============================

public struct KeyValueList {
    public let items: ArrayList<(String, String)>

    public init() {
        this.items = ArrayList<(String, String)>()
    }

    public func add(key: String, value: String): Unit {
        items.add((key, value))
    }

    public func toPlain(): String {
        var lines = ArrayList<String>()
        for ((k, v) in items) {
            lines.add("${k}: ${v}")
        }
        joinLines(lines)
    }

    public func toAnsi(): String {
        var lines = ArrayList<String>()
        var keyW = 0
        for ((k, _) in items) {
            let w = displayWidth(k)
            if (w > keyW) {
                keyW = w
            }
        }
        for ((k, v) in items) {
            lines.add("${paint(padDisplay(k, keyW), "muted")}  ${v}")
        }
        joinLines(lines)
    }
}

// ============================ 当前时间戳 ============================

// "HH:MM:SS"（UTC；对齐 Python datetime.now().strftime("%H:%M:%S") 的格式）
public func nowTimestamp(): String {
    let ms = DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()
    let totalSec = ms / 1000
    let h = (totalSec / 3600) % 24
    let m = (totalSec / 60) % 60
    let s = totalSec % 60
    "${two(h)}:${two(m)}:${two(s)}"
}

func two(v: Int64): String {
    if (v < 10) { "0${v}" } else { "${v}" }
}
