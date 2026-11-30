package ppc_ansi

/*
 * 布局组合（M1 / T1.4）。
 *
 * 对齐 Python: src/cli/design/layouts.py。
 *  - WelcomeLayout：品牌欢迎屏（横幅 + 命令表 + 提示卡）
 *  - CommandHelpLayout：命令帮助（用法行 + 选项表）
 *  - TaskDashboardLayout：实时任务看板（进度条 + 统计格）
 *  - CompletionReportLayout：完成汇总（评价 + 错误分布表）
 *  - ConfigPreviewLayout：配置预览（键值面板）
 *  - ErrorLayout：错误页（标题 + 消息 + 建议）
 *  - StepLayout：步骤列表（编号 + 状态图标）
 * 每个布局 toPlain()/toAnsi() 双出口。
 */

import std.collection.ArrayList

// 秒 → "1h23m45s" / "12m03s" / "45s"（对齐 ppc_utils.formatDuration 语义）
func formatDurationShort(seconds: Float64): String {
    if (seconds < 0.0) {
        return "0s"
    }
    let total = Int64(seconds)
    let h = total / 3600
    let m = (total % 3600) / 60
    let s = total % 60
    if (h > 0) {
        "${h}h${twoPad(m)}m${twoPad(s)}s"
    } else if (m > 0) {
        "${m}m${twoPad(s)}s"
    } else {
        "${s}s"
    }
}

func twoPad(v: Int64): String {
    if (v < 10) { "0${v}" } else { "${v}" }
}

func fmt2(v: Float64): String {
    // 保留两位小数（四舍五入）
    let scaled = v * 100.0
    var r = scaled
    if (r >= 0.0) { r = r + 0.5 } else { r = r - 0.5 }
    let i = Int64(r)
    let intPart = i / 100
    let frac = i % 100
    let sign = if (v < 0.0 && i != 0) { "-" } else { "" }
    let absInt = if (intPart < 0) { -intPart } else { intPart }
    let absFrac = if (frac < 0) { -frac } else { frac }
    "${sign}${absInt}.${twoPad(absFrac)}"
}

func fmt1(v: Float64): String {
    let scaled = v * 10.0
    var r = scaled
    if (r >= 0.0) { r = r + 0.5 } else { r = r - 0.5 }
    let i = Int64(r)
    let intPart = i / 10
    let frac = i % 10
    let absInt = if (intPart < 0) { -intPart } else { intPart }
    let absFrac = if (frac < 0) { -frac } else { frac }
    "${absInt}.${absFrac}"
}

// ============================ Welcome ============================

public struct WelcomeLayout {
    public let version: String
    public let tagline: String
    public let commands: ArrayList<(String, String)> // (命令, 说明)
    public let tips: ArrayList<String>

    public init(version: String, tagline: String, commands: ArrayList<(String, String)>,
        tips: ArrayList<String>) {
        this.version = version
        this.tagline = tagline
        this.commands = commands
        this.tips = tips
    }

    public func toPlain(): String {
        var blocks = ArrayList<String>()
        var banner = ArrayList<String>()
        banner.add("PPC_NEXT")
        banner.add("")
        banner.add("版本 ${version}")
        banner.add(tagline)
        blocks.add(Panel(Some("${getIcon("rocket")} 欢迎使用 PPC_NEXT"), banner, style: "primary").toPlain())
        let table = Table(Some("${getIcon("book")} 常用命令"), arrayListOf2("命令", "说明"))
        for ((cmd, desc) in commands) {
            let row = ArrayList<String>()
            row.add(cmd)
            row.add(desc)
            table.addRow(row)
        }
        blocks.add(table.toPlain())
        var tipLines = ArrayList<String>()
        for (t in tips) {
            tipLines.add("  ${getIcon("info")} ${t}")
        }
        blocks.add(Panel(Some("${getIcon("star")} 快速入门"), tipLines, style: "accent").toPlain())
        joinBlocks(blocks)
    }

    public func toAnsi(): String {
        var blocks = ArrayList<String>()
        var banner = ArrayList<String>()
        banner.add(paint("PPC_NEXT", "primary"))
        banner.add("")
        banner.add(paint("版本 ${version}", "accent"))
        banner.add(paint(tagline, "secondary"))
        blocks.add(Panel(Some(paint("${getIcon("rocket")} 欢迎使用 PPC_NEXT", "accent")), banner,
            style: "primary").toAnsi())
        let table = Table(Some("${getIcon("book")} 常用命令"), arrayListOf2("命令", "说明"))
        for ((cmd, desc) in commands) {
            let row = ArrayList<String>()
            row.add(paint(cmd, "accent"))
            row.add(desc)
            table.addRow(row)
        }
        blocks.add(table.toAnsi())
        var tipLines = ArrayList<String>()
        for (t in tips) {
            tipLines.add("  ${getIcon("info")} ${t}")
        }
        blocks.add(Panel(Some(paint("${getIcon("star")} 快速入门", "accent")), tipLines,
            style: "accent").toAnsi())
        joinBlocks(blocks)
    }
}

func arrayListOf2(a: String, b: String): ArrayList<String> {
    let l = ArrayList<String>()
    l.add(a)
    l.add(b)
    l
}

func joinBlocks(blocks: ArrayList<String>): String {
    var sb = StringBuilder()
    var first = true
    for (b in blocks) {
        if (!first) {
            sb.append("\n\n")
        }
        sb.append(b)
        first = false
    }
    sb.toString()
}

// ============================ CommandHelp ============================

public struct CommandHelpLayout {
    public let command: String
    public let usage: String
    public let description: String
    public let options: ArrayList<(String, String)> // (选项, 说明)

    public init(command: String, usage: String, description: String,
        options: ArrayList<(String, String)>) {
        this.command = command
        this.usage = usage
        this.description = description
        this.options = options
    }

    public func toPlain(): String {
        var blocks = ArrayList<String>()
        var head = ArrayList<String>()
        head.add(usage)
        head.add("")
        head.add(description)
        blocks.add(Panel(Some(command), head, style: "info").toPlain())
        if (options.size > 0) {
            let table = Table(Some("选项"), arrayListOf2("选项", "说明"))
            for ((opt, desc) in options) {
                let row = ArrayList<String>()
                row.add(opt)
                row.add(desc)
                table.addRow(row)
            }
            blocks.add(table.toPlain())
        }
        joinBlocks(blocks)
    }

    public func toAnsi(): String {
        var blocks = ArrayList<String>()
        var head = ArrayList<String>()
        head.add(paint(usage, "accent"))
        head.add("")
        head.add(description)
        blocks.add(Panel(Some(command), head, style: "info").toAnsi())
        if (options.size > 0) {
            let table = Table(Some("选项"), arrayListOf2("选项", "说明"))
            for ((opt, desc) in options) {
                let row = ArrayList<String>()
                row.add(paint(opt, "muted"))
                row.add(desc)
                table.addRow(row)
            }
            blocks.add(table.toAnsi())
        }
        joinBlocks(blocks)
    }
}

// ============================ TaskDashboard ============================

public struct TaskDashboardLayout {
    public let total: Int64
    public let completed: Int64
    public let failed: Int64
    public let currentTask: Option<String>
    public let speed: Float64
    public let elapsed: Float64
    public let eta: Float64

    public init(total: Int64, completed: Int64, failed: Int64, currentTask: Option<String>,
        speed: Float64, elapsed: Float64, eta: Float64) {
        this.total = total
        this.completed = completed
        this.failed = failed
        this.currentTask = currentTask
        this.speed = speed
        this.elapsed = elapsed
        this.eta = eta
    }

    func headerText(): String {
        var t = "${getIcon("chart")} 实时任务看板"
        match (currentTask) {
            case Some(ct) => t += " - ${ct}"
            case None => ()
        }
        t
    }

    func statLines(): ArrayList<String> {
        let current = completed + failed
        var lines = ArrayList<String>()
        lines.add("总任务    ${total}")
        lines.add("已完成    ${completed}")
        lines.add("失败      ${failed}")
        lines.add("进度      ${current}/${total}")
        lines.add("速度      ${fmt2(speed)} 任务/秒")
        lines.add("已用时间  ${formatDurationShort(elapsed)}")
        lines.add("预计剩余  ${formatDurationShort(eta)}")
        lines
    }

    public func toPlain(): String {
        var blocks = ArrayList<String>()
        let current = completed + failed
        blocks.add(Message("info", headerText()).toPlain())
        blocks.add(progressBarText(current, total, width: 20))
        blocks.add(Panel(Some("任务统计"), statLines(), style: "info").toPlain())
        joinBlocks(blocks)
    }

    public func toAnsi(): String {
        var blocks = ArrayList<String>()
        let current = completed + failed
        blocks.add(Message("info", headerText()).toAnsi())
        blocks.add(progressBarAnsi(current, total, width: 20))
        blocks.add(Panel(Some("任务统计"), statLines(), style: "info").toAnsi())
        joinBlocks(blocks)
    }
}

// ============================ CompletionReport ============================

public struct CompletionReportLayout {
    public let total: Int64
    public let completed: Int64
    public let failed: Int64
    public let elapsed: Float64
    public let errorTypeCounts: ArrayList<(String, Int64)> // (错误类型, 数)
    public let retries: Int64

    public init(total: Int64, completed: Int64, failed: Int64, elapsed: Float64,
        errorTypeCounts: ArrayList<(String, Int64)>, retries: Int64) {
        this.total = total
        this.completed = completed
        this.failed = failed
        this.elapsed = elapsed
        this.errorTypeCounts = errorTypeCounts
        this.retries = retries
    }

    public func successRate(): Float64 {
        if (total <= 0) {
            return 0.0
        }
        (Float64(completed) / Float64(total)) * 100.0
    }

    func rateStyle(): String {
        let rate = successRate()
        if (rate >= 90.0) {
            return "success"
        }
        if (rate >= 70.0) {
            return "warning"
        }
        "error"
    }

    func summaryLines(): ArrayList<String> {
        let rate = successRate()
        let resultText = match (rateStyle()) {
            case "success" => "优秀"
            case "warning" => "良好"
            case _ => "需改进"
        }
        var lines = ArrayList<String>()
        lines.add("总体评价：${resultText} (${fmt1(rate)}%)")
        lines.add("")
        lines.add("总任务数：${total}")
        lines.add("成功：${completed}")
        lines.add("失败：${failed}")
        lines.add("总用时：${formatDurationShort(elapsed)}")
        if (retries > 0) {
            lines.add("总重试次数：${retries}")
        }
        lines
    }

    public func toPlain(): String {
        var blocks = ArrayList<String>()
        blocks.add(Panel(Some("${getIcon("star")} 处理结果汇总"), summaryLines(),
            style: rateStyle()).toPlain())
        if (errorTypeCounts.size > 0) {
            var totalErrors = 0
            for ((_, c) in errorTypeCounts) {
                totalErrors += c
            }
            let table = Table(Some("${getIcon("info")} 错误类型分布"),
                arrayListOf2("错误类型", "数量"))
            for ((et, c) in errorTypeCounts) {
                let pct = if (totalErrors > 0) { (Float64(c) / Float64(totalErrors)) * 100.0 } else { 0.0 }
                let row = ArrayList<String>()
                row.add(et)
                row.add("${c} (${fmt1(pct)}%)")
                table.addRow(row)
            }
            blocks.add(table.toPlain())
        }
        joinBlocks(blocks)
    }

    public func toAnsi(): String {
        var blocks = ArrayList<String>()
        let st = rateStyle()
        var lines = ArrayList<String>()
        let summary = summaryLines()
        for (i in 0..summary.size) {
            if (i == 0) {
                lines.add(paint(summary[i], st))
            } else {
                lines.add(summary[i])
            }
        }
        blocks.add(Panel(Some("${getIcon("star")} 处理结果汇总"), lines, style: st).toAnsi())
        if (errorTypeCounts.size > 0) {
            var totalErrors = 0
            for ((_, c) in errorTypeCounts) {
                totalErrors += c
            }
            let table = Table(Some("${getIcon("info")} 错误类型分布"),
                arrayListOf2("错误类型", "数量"))
            for ((et, c) in errorTypeCounts) {
                let pct = if (totalErrors > 0) { (Float64(c) / Float64(totalErrors)) * 100.0 } else { 0.0 }
                let row = ArrayList<String>()
                row.add(et)
                row.add("${c} (${fmt1(pct)}%)")
                table.addRow(row)
            }
            blocks.add(table.toAnsi())
        }
        joinBlocks(blocks)
    }
}

// ============================ ConfigPreview ============================

public struct ConfigPreviewLayout {
    public let title: String
    public let items: ArrayList<(String, String)>

    public init(title: String, items: ArrayList<(String, String)>) {
        this.title = title
        this.items = items
    }

    public func toPlain(): String {
        var lines = ArrayList<String>()
        for ((k, v) in items) {
            lines.add("${k}: ${v}")
        }
        Panel(Some(title), lines, style: "info").toPlain()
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
            lines.add("${paint(padDisplay(k, keyW), "muted")}  ${paint(v, "secondary")}")
        }
        Panel(Some(title), lines, style: "info").toAnsi()
    }
}

// ============================ Error ============================

public struct ErrorLayout {
    public let errorType: String
    public let message: String
    public let suggestions: ArrayList<String>

    public init(errorType: String, message: String, suggestions: ArrayList<String>) {
        this.errorType = errorType
        this.message = message
        this.suggestions = suggestions
    }

    func bodyLines(): ArrayList<String> {
        var lines = ArrayList<String>()
        lines.add("${getIcon("error")} ${errorType}")
        lines.add("")
        lines.add(message)
        if (suggestions.size > 0) {
            lines.add("")
            lines.add("建议：")
            for (s in suggestions) {
                lines.add("  ${getIcon("detail")} ${s}")
            }
        }
        lines
    }

    public func toPlain(): String {
        Panel(Some("出错了"), bodyLines(), style: "error").toPlain()
    }

    public func toAnsi(): String {
        Panel(Some("出错了"), bodyLines(), style: "error").toAnsi()
    }
}

// ============================ Step ============================

public enum StepStatus {
    | Pending
    | Running
    | Done
    | Failed

    func iconName(): String {
        match (this) {
            case Pending => "pending"
            case Running => "running"
            case Done => "completed"
            case Failed => "error"
        }
    }
}

public struct StepLayout {
    public let steps: ArrayList<(String, StepStatus)>

    public init(steps: ArrayList<(String, StepStatus)>) {
        this.steps = steps
    }

    func linesFor(colorize: Bool): ArrayList<String> {
        var lines = ArrayList<String>()
        var i = 1
        for ((name, st) in steps) {
            let icon = getIcon(st.iconName())
            let line = "[${icon}] 第${i}步：${name}"
            if (colorize) {
                let styleName = match (st) {
                    case Done => "success"
                    case Failed => "error"
                    case Running => "accent"
                    case Pending => "muted"
                }
                lines.add(paint(line, styleName))
            } else {
                lines.add(line)
            }
            i += 1
        }
        lines
    }

    public func toPlain(): String {
        Panel(Some("执行步骤"), linesFor(false), style: "info").toPlain()
    }

    public func toAnsi(): String {
        Panel(Some("执行步骤"), linesFor(true), style: "info").toAnsi()
    }
}
