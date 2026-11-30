package ppc_ansi

/*
 * 业务面板（M1 / T1.4）。
 *
 * 对齐 Python: src/cli/panels.py 的 ErrorSuggestions 与 PanelsMixin 面板族。
 *  - ErrorSuggestions：错误类型 → 修复建议（内置表 + 可扩展）
 *  - errorPanel/successPanel/warningPanel：三态面板
 *  - statsPanel/completionReport：统计与完成报告
 *  - miniProgressBar：迷你进度条（对齐 _create_mini_progress_bar）
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.sync.ReentrantMutex

// ============================ 错误建议 ============================

public class ErrorSuggestions {
    private static let mtx = ReentrantMutex()
    private static var table = buildDefaultSuggestions()

    private static func buildDefaultSuggestions(): HashMap<String, ArrayList<String>> {
        let m = HashMap<String, ArrayList<String>>()
        addAll(m, "FileNotFoundError", ["检查文件路径是否正确", "确认文件是否存在", "检查文件权限"])
        addAll(m, "PermissionError", ["以管理员权限运行", "检查文件/目录权限", "关闭占用文件的程序"])
        addAll(m, "NetworkError", ["检查网络连接", "检查代理设置", "稍后重试"])
        addAll(m, "ConnectionError", ["检查网络连接", "检查服务器地址是否正确", "检查防火墙设置"])
        addAll(m, "TimeoutError", ["检查网络连接稳定性", "增加超时时间设置", "稍后重试"])
        addAll(m, "ValueError", ["检查输入参数是否正确", "查看命令帮助信息", "确认参数格式是否符合要求"])
        addAll(m, "TypeError", ["检查参数类型是否正确", "查看API文档确认参数要求"])
        addAll(m, "KeyError", ["检查配置文件是否完整", "确认必需的配置项是否存在"])
        addAll(m, "ImportError", ["检查依赖是否已安装", "运行安装器补齐依赖", "检查运行环境是否正确"])
        addAll(m, "OSError", ["检查系统资源是否充足", "检查磁盘空间", "检查文件系统权限"])
        addAll(m, "default", ["查看详细日志获取更多信息", "使用 --verbose 参数获取详细输出"])
        m
    }

    private static func addAll(m: HashMap<String, ArrayList<String>>, key: String,
        items: Array<String>): Unit {
        let l = ArrayList<String>()
        for (i in items) {
            l.add(i)
        }
        m.add(key, l)
    }

    public static func getSuggestions(errorType: String): ArrayList<String> {
        synchronized(mtx) {
            match (table.get(errorType)) {
                case Some(l) =>
                    let out = ArrayList<String>()
                    for (s in l) {
                        out.add(s)
                    }
                    return out
                case None => ()
            }
            match (table.get("default")) {
                case Some(l) =>
                    let dft = ArrayList<String>()
                    for (s in l) {
                        dft.add(s)
                    }
                    return dft
                case None => ()
            }
            return ArrayList<String>()
        }
    }

    public static func addSuggestion(errorType: String, suggestions: ArrayList<String>): Unit {
        synchronized(mtx) {
            match (table.get(errorType)) {
                case Some(l) =>
                    for (s in suggestions) {
                        l.add(s)
                    }
                case None => table.add(errorType, suggestions)
            }
        }
    }
}

// ============================ 面板族构造器 ============================

// 旧风格 style 名 → tokens 语义名（对齐 Python PanelsMixin.style_map）
func mapStyle(style: String): String {
    if (style == "blue") {
        return "info"
    }
    if (style == "green") {
        return "success"
    }
    if (style == "yellow" || style == "orange") {
        return "warning"
    }
    if (style == "red") {
        return "error"
    }
    style
}

/*
 * 按当前输出模式渲染面板到 stdout：
 * TTY → ANSI；非 TTY / no_color → 纯文本（fallback 原则）。
 */
public func emitPanel(panel: Panel): Unit {
    if (noColor() || !isTty()) {
        println(panel.toPlain())
    } else {
        println(panel.toAnsi())
    }
}

// 通用面板
public func panel(content: String, title!: Option<String> = None, style!: String = "info"): Panel {
    Panel(title, splitToList(content), style: mapStyle(style))
}

func splitToList(content: String): ArrayList<String> {
    let l = ArrayList<String>()
    let arr = content.split("\n", removeEmpty: false)
    for (i in 0..arr.size) {
        l.add(arr[i])
    }
    l
}

// 错误面板：标题 + 消息 + 建议（对齐 error_panel）
public func errorPanel(message: String, errorType!: String = "错误",
    suggestions!: ArrayList<String> = ErrorSuggestions.getSuggestions("default")): Panel {
    var lines = ArrayList<String>()
    lines.add("${getIcon("error")} ${message}")
    if (suggestions.size > 0) {
        lines.add("")
        lines.add("建议：")
        for (s in suggestions) {
            lines.add("  ${getIcon("detail")} ${s}")
        }
    }
    Panel(Some("${getIcon("error")} ${errorType}"), lines, style: "error")
}

// 成功面板（对齐 success_panel；details 追加键值行）
public func successPanel(message: String, title!: String = "成功",
    details!: ArrayList<(String, String)> = ArrayList<(String, String)>()): Panel {
    var lines = ArrayList<String>()
    lines.add("${getIcon("success")} ${message}")
    if (details.size > 0) {
        lines.add("")
        for ((k, v) in details) {
            lines.add("  ${k}: ${v}")
        }
    }
    Panel(Some("${getIcon("success")} ${title}"), lines, style: "success")
}

// 警告面板（对齐 warning_panel）
public func warningPanel(message: String, title!: String = "警告",
    hint!: Option<String> = None): Panel {
    var lines = ArrayList<String>()
    lines.add("${getIcon("warning")} ${message}")
    match (hint) {
        case Some(h) =>
            lines.add("")
            lines.add("${getIcon("info")} ${h}")
        case None => ()
    }
    Panel(Some("${getIcon("warning")} ${title}"), lines, style: "warning")
}

// 实时统计面板（对齐 stats_panel：两列 key/value 网格）
public func statsPanel(items: ArrayList<(String, String)>, title!: String = "实时统计"): Panel {
    var lines = ArrayList<String>()
    var keyW = 0
    for ((k, _) in items) {
        let w = displayWidth(k)
        if (w > keyW) {
            keyW = w
        }
    }
    for ((k, v) in items) {
        lines.add("${padDisplay(k, keyW)}  ${v}")
    }
    Panel(Some(title), lines, style: "info")
}

// 完成报告面板（对齐 enhanced_stats_panel + completion_report 的合并视图）
public func completionReportPanel(total: Int64, completed: Int64, failed: Int64,
    elapsed: Float64, retries!: Int64 = 0,
    errorTypeCounts!: ArrayList<(String, Int64)> = ArrayList<(String, Int64)>()): Panel {
    let layout = CompletionReportLayout(total, completed, failed, elapsed, errorTypeCounts, retries)
    let lines = splitToList(layout.toPlain())
    Panel(Some("处理结果汇总"), lines, style: layout.rateStyle())
}

// 迷你进度条（对齐 _create_mini_progress_bar：width 默认 20）
public func miniProgressBar(current: Int64, total: Int64, width!: Int64 = 20): String {
    progressBarText(current, total, width: width)
}
