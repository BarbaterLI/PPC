package ppc_ansi

/*
 * 设计令牌（M1 / T1.4）。
 *
 * 对齐 Python: src/cli/design/tokens.py。
 *  - 语义色板 / 间距 / 图标（ASCII+emoji 双形态）/ 字体令牌
 *  - 全局 no_color / no_emoji 开关（对应 --no-color / --no-emoji）
 *  - TTY 探测 fallback 链：FORCE_COLOR → NO_COLOR → /dev/tty 可开 → TERM
 *  - 语义令牌 → ANSI SGR 转义序列生成（256 色 + 粗体/暗淡）
 */

import std.env.getVariable
import std.sync.ReentrantMutex

// ============================ 全局开关 ============================

class BoolFlag {
    private var v = false
    private let mtx = ReentrantMutex()

    public func store(value: Bool): Unit {
        synchronized(mtx) {
            v = value
        }
    }

    public func load(): Bool {
        synchronized(mtx) {
            v
        }
    }
}

let NO_COLOR_FLAG = BoolFlag()
let NO_EMOJI_FLAG = BoolFlag()

public func setNoColor(value: Bool): Unit {
    NO_COLOR_FLAG.store(value)
}

public func setNoEmoji(value: Bool): Unit {
    NO_EMOJI_FLAG.store(value)
}

public func noColor(): Bool {
    NO_COLOR_FLAG.load()
}

public func noEmoji(): Bool {
    NO_EMOJI_FLAG.load()
}

// ============================ TTY 探测（fallback 链） ============================

/*
 * stdout 是否为交互终端。按 fallback 原则逐级判定：
 *   1. FORCE_COLOR=1/true → 恒真（CI 强制色）
 *   2. NO_COLOR 非空      → 恒假（no-color.org 约定）
 *   3. TERM 存在且非 dumb → 真（交互 shell 均设置；cron/CI 通常无）
 *   4. 其余 → 假
 * 结果缓存（进程内不变）。注：仓颉标准库无 isatty，
 * 以环境变量链近似（File 打开 /dev/tty 会阻塞读取，不可用作探测）。
 */
let TTY_CACHE = TtyCache()

public func isTty(): Bool {
    if (TTY_CACHE.resolved()) {
        return TTY_CACHE.get()
    }
    // 1. FORCE_COLOR 覆盖
    match (getVariable("FORCE_COLOR")) {
        case Some(v) =>
            if (v == "1" || v == "true" || v == "yes" || v == "on") {
                TTY_CACHE.set(true)
                return true
            }
        case None => ()
    }
    // 2. NO_COLOR 约定
    match (getVariable("NO_COLOR")) {
        case Some(v) =>
            if (v.size > 0) {
                TTY_CACHE.set(false)
                return false
            }
        case None => ()
    }
    // 3. TERM 兜底
    match (getVariable("TERM")) {
        case Some(t) =>
            if (t.size > 0 && t != "dumb") {
                TTY_CACHE.set(true)
                return true
            }
        case None => ()
    }
    TTY_CACHE.set(false)
    false
}

class TtyCache {
    private var cached = false
    private var resolvedFlag = false
    private let mtx = ReentrantMutex()

    public func get(): Bool {
        synchronized(mtx) {
            cached
        }
    }

    public func resolved(): Bool {
        synchronized(mtx) {
            resolvedFlag
        }
    }

    public func set(v: Bool): Unit {
        synchronized(mtx) {
            if (!resolvedFlag) {
                cached = v
                resolvedFlag = true
            }
        }
    }
}

// ============================ 语义色令牌 ============================

/*
 * 语义色（对齐 Python ColorTokens 的 hex 值，并给出 256 色近似码）。
 * hex 仅注释保留；实际渲染用 256 色码（终端兼容面最大）。
 */
public enum AnsiColor {
    | Success   // #27AE60 绿
    | Error     // #E74C3C 红
    | Warning   // #F1C40F 黄
    | Info      // #3498DB 蓝
    | Accent    // #F39C12 橙
    | Primary   // #4A90D9 蓝
    | Secondary // #2ECC71 绿
    | Muted     // #7F8C8D 灰
    | Border    // #ECF0F1 浅灰
    | Plain     // 无色

    // 256 色码
    public func code256(): Int64 {
        match (this) {
            case Success => 71
            case Error => 203
            case Warning => 220
            case Info => 74
            case Accent => 208
            case Primary => 68
            case Secondary => 78
            case Muted => 245
            case Border => 255
            case Plain => -1
        }
    }

    public static func fromName(s: String): Option<AnsiColor> {
        if (s == "success") {
            return Some(Success)
        }
        if (s == "error") {
            return Some(Error)
        }
        if (s == "warning") {
            return Some(Warning)
        }
        if (s == "info") {
            return Some(Info)
        }
        if (s == "accent") {
            return Some(Accent)
        }
        if (s == "primary") {
            return Some(Primary)
        }
        if (s == "secondary") {
            return Some(Secondary)
        }
        if (s == "muted") {
            return Some(Muted)
        }
        if (s == "border") {
            return Some(Border)
        }
        if (s == "plain" || s == "blue") {
            return Some(Info)
        }
        if (s == "green") {
            return Some(Success)
        }
        if (s == "red") {
            return Some(Error)
        }
        if (s == "yellow") {
            return Some(Warning)
        }
        return None
    }
}

// ============================ 间距 / 图标 / 字体 ============================

public enum Spacing {
    | Xs | Sm | Md | Lg | Xl

    public func cells(): Int64 {
        match (this) {
            case Xs => 1
            case Sm => 2
            case Md => 4
            case Lg => 6
            case Xl => 8
        }
    }
}

/*
 * 图标令牌：(ascii, emoji) 二元组。no_emoji=false 时用 emoji。
 * 对齐 Python IconTokens。
 */
public func getIcon(name: String): String {
    let useEmoji = !noEmoji()
    let table: Array<(String, String, String)> = [
        ("success", "+", "✓"),
        ("error", "-", "✗"),
        ("warning", "!", "⚠"),
        ("info", "i", "ℹ"),
        ("detail", ".", "·"),
        ("pending", "o", "○"),
        ("running", "*", "◐"),
        ("completed", "+", "✓"),
        ("skipped", ">", "→"),
        ("gear", "G", "⚙"),
        ("rocket", "R", "🚀"),
        ("book", "B", "📖"),
        ("chart", "C", "📊"),
        ("clock", "T", "⏱"),
        ("file", "F", "📄"),
        ("folder", "D", "📁"),
        ("sound", "S", "🔊"),
        ("microphone", "M", "🎤"),
        ("star", "*", "⭐"),
        ("link", "L", "🔗"),
    ]
    for ((key, ascii, emoji) in table) {
        if (key == name) {
            return if (useEmoji) { emoji } else { ascii }
        }
    }
    ""
}

// ============================ 样式（语义 → ANSI） ============================

public enum TextStyle {
    | Normal
    | Bold
    | Dim
    | BoldDim

    public func sgrPrefix(): String {
        match (this) {
            case Normal => ""
            case Bold => "\u{1b}[1m"
            case Dim => "\u{1b}[2m"
            case BoldDim => "\u{1b}[1;2m"
        }
    }
}

/*
 * 取语义样式（对齐 Python get_style）：no_color 或非 TTY 时返回空串前缀。
 * 返回形如 "\u{1b}[1;38;5;203m" 的完整前缀。
 */
public func getStyle(name: String): String {
    if (noColor() || !isTty()) {
        return ""
    }
    let color = AnsiColor.fromName(name)
    match (color) {
        case Some(c) =>
            let code = c.code256()
            if (code < 0) {
                return ""
            }
            // 语义级 → 粗细映射：error/success/warning 加粗，其余正常
            let bold = name == "error" || name == "success" || name == "warning"
            let prefix = if (bold) { "1;38;5;" } else { "38;5;" }
            "\u{1b}[${prefix}${code}m"
        case None => ""
    }
}

// 复位序列
public const ANSI_RESET: String = "\u{1b}[0m"

// 应用样式到文本（无样式时原样返回）
public func paint(text: String, styleName: String): String {
    let s = getStyle(styleName)
    if (s.size == 0) {
        return text
    }
    "${s}${text}${ANSI_RESET}"
}

// ============================ 显示宽度（CJK 感知） ============================

/*
 * 终端显示宽度：CJK/全角 2、组合用 0、其余 1。
 * 对齐 Python 的 wcwidth 语义（East Asian Wide/Fullwidth → 2）。
 */
public func displayWidth(text: String): Int64 {
    var w = 0
    for (r in text.toRuneArray()) {
        w += runeWidth(r)
    }
    w
}

public func runeWidth(r: Rune): Int64 {
    let c = UInt32(r)
    // 控制字符 / 组合用区
    if (c == 0u32 || (c >= 0x0300u32 && c <= 0x036Fu32) || c == 0x200Bu32 || c == 0xFEFFu32) {
        return 0
    }
    // CJK 统一表意 / 扩展A / 兼容表意 / 全角形式 / CJK 标点 / 假名 / 谚文
    if ((c >= 0x1100u32 && c <= 0x115Fu32) ||
        (c >= 0x2E80u32 && c <= 0x303Eu32) ||
        (c >= 0x3041u32 && c <= 0x33FFu32) ||
        (c >= 0x3400u32 && c <= 0x4DBFu32) ||
        (c >= 0x4E00u32 && c <= 0x9FFFu32) ||
        (c >= 0xA000u32 && c <= 0xA4CFu32) ||
        (c >= 0xAC00u32 && c <= 0xD7A3u32) ||
        (c >= 0xF900u32 && c <= 0xFAFFu32) ||
        (c >= 0xFE30u32 && c <= 0xFE4Fu32) ||
        (c >= 0xFF00u32 && c <= 0xFF60u32) ||
        (c >= 0xFFE0u32 && c <= 0xFFE6u32) ||
        (c >= 0x20000u32 && c <= 0x2FFFDu32) ||
        (c >= 0x30000u32 && c <= 0x3FFFDu32)) {
        return 2
    }
    // Emoji 区（粗略）
    if ((c >= 0x1F300u32 && c <= 0x1FAFFu32) || c == 0x2600u32 || c == 0x2713u32 || c == 0x2717u32) {
        return 2
    }
    1
}

// 按显示宽度填充右侧空格（对齐表格列）
public func padDisplay(text: String, width: Int64): String {
    let w = displayWidth(text)
    var out = text
    var i = w
    while (i < width) {
        out += " "
        i += 1
    }
    out
}

// 按显示宽度截断（右侧加 …）
public func truncateDisplay(text: String, maxWidth: Int64): String {
    if (displayWidth(text) <= maxWidth) {
        return text
    }
    var w = 0
    var sb = StringBuilder()
    for (r in text.toRuneArray()) {
        let rw = runeWidth(r)
        if (w + rw > maxWidth - 1) {
            break
        }
        sb.append(r)
        w += rw
    }
    "${sb.toString()}…"
}
