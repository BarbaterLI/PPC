package ppc_ansi

/*
 * 进度显示（M1 / T1.4）。
 *
 * 对齐 Python: src/cli/simple_progress.py。
 *  - progressBarText/Ansi：迷你进度条（"[####----] 40%"）
 *  - SimpleProgressHandler：任务统计回调处理器（register/start/complete/retry），
 *    线程安全；render=true 时单行 \r 重绘（100ms 节流），stop() 换行收尾。
 *  - 渲染与非渲染解耦（fallback 原则：非 TTY / json / quiet 模式只累计统计）
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.sync.ReentrantMutex
import std.time.MonoTime

// ============================ 迷你进度条 ============================

// "[####------] 40%"（总宽 = width + 括号2 + 空格1 + 百分比文本）
public func progressBarText(current: Int64, total: Int64, width!: Int64 = 20): String {
    let cur = if (current < 0) { 0 } else { current }
    let tot = if (total <= 0) { 1 } else { total }
    let pct = if (cur >= tot) { 100 } else { (cur * 100) / tot }
    let filled = if (cur >= tot) { width } else { (cur * width) / tot }
    var bar = StringBuilder()
    bar.append("[")
    var i = 0
    while (i < filled) {
        bar.append("#")
        i += 1
    }
    while (i < width) {
        bar.append("-")
        i += 1
    }
    bar.append("] ${pct}%")
    bar.toString()
}

// 带色进度条：已完成段着 success 色
public func progressBarAnsi(current: Int64, total: Int64, width!: Int64 = 20): String {
    let plain = progressBarText(current, total, width: width)
    // 纯 ASCII 文本，字节索引安全：找 % 与 ] 的位置
    var pctIdx = -1
    var barEnd = -1
    let bytes = plain.toArray()
    for (i in 0..bytes.size) {
        if (bytes[i] == b'%') {
            pctIdx = Int64(i)
        }
        if (bytes[i] == b']' && barEnd < 0) {
            barEnd = Int64(i)
        }
    }
    if (pctIdx < 0 || barEnd < 0) {
        return plain
    }
    let pctStart = if (pctIdx - 3 >= 0) { pctIdx - 3 } else { 0 }
    let bar = plain[0..(barEnd + 1)]
    let pct = plain[pctStart..pctIdx]
    "${paint(bar, "success")} ${pct}%"
}

// ============================ 任务信息 ============================

public enum TaskState {
    | Pending
    | Running
    | Completed
    | Failed
    | Retrying
}

public struct SimpleTaskInfo {
    public let name: String
    public var state: TaskState
    public var error: Option<String>

    init(name: String) {
        this.name = name
        this.state = TaskState.Pending
        this.error = None
    }
}

// ============================ SimpleProgressHandler ============================

/*
 * 简单进度处理器（对齐 Python SimpleProgressHandler）。
 *
 * render=false（默认由调用方按 isTty()/输出模式决定）：纯统计，不打印。
 * render=true：每次事件后节流重绘单行看板（100ms）；stop() 打印最终换行。
 */
public class SimpleProgressHandler {
    private let mtx = ReentrantMutex()
    private var totalTasks: Int64
    private var originalTotal: Int64
    private var completed: Int64 = 0
    private var failed: Int64 = 0
    private var totalRetries: Int64 = 0
    private var taskInfos = HashMap<String, SimpleTaskInfo>()
    private var currentTask: Option<String> = None
    private var startTime: Option<MonoTime> = None
    private let render: Bool
    private var lastPaint: MonoTime
    private var printed = false

    public init(totalTasks: Int64, render!: Bool = false) {
        this.totalTasks = totalTasks
        this.originalTotal = totalTasks
        this.render = render
        this.lastPaint = MonoTime.now()
    }

    public func start(): Unit {
        synchronized(mtx) {
            startTime = Some(MonoTime.now())
        }
        updateDisplay()
    }

    public func stop(): Unit {
        synchronized(mtx) {
            if (render && printed) {
                print("\n")
                printed = false
            }
        }
    }

    public func registerTask(taskId: String, name: String): Unit {
        synchronized(mtx) {
            taskInfos.add(taskId, SimpleTaskInfo(name))
        }
    }

    public func setTotalTasks(n: Int64): Unit {
        synchronized(mtx) {
            totalTasks = n
            originalTotal = n
        }
        updateDisplay()
    }

    public func onSegmentComplete(success: Bool): Unit {
        synchronized(mtx) {
            if (success) {
                completed += 1
            } else {
                failed += 1
            }
        }
        updateDisplay()
    }

    public func onTaskStart(taskId: String): Unit {
        synchronized(mtx) {
            match (taskInfos.get(taskId)) {
                case Some(info0) =>
                    var info = info0
                    info.state = TaskState.Running
                    taskInfos.add(taskId, info)
                    currentTask = Some(taskId)
                case None => ()
            }
        }
        updateDisplay()
    }

    public func onTaskComplete(taskId: String, success: Bool, error!: Option<String> = None): Unit {
        synchronized(mtx) {
            match (taskInfos.get(taskId)) {
                case Some(info0) =>
                    var info = info0
                    info.state = if (success) { TaskState.Completed } else { TaskState.Failed }
                    info.error = error
                    taskInfos.add(taskId, info)
                    if (success) {
                        completed += 1
                    } else {
                        failed += 1
                    }
                case None => ()
            }
        }
        updateDisplay()
    }

    public func onRetry(taskId: String, attempt: Int64, error: String, delay: Float64): Unit {
        synchronized(mtx) {
            totalRetries += 1
            match (taskInfos.get(taskId)) {
                case Some(info0) =>
                    var info = info0
                    info.state = TaskState.Retrying
                    info.error = Some(error)
                    taskInfos.add(taskId, info)
                case None => ()
            }
        }
        updateDisplay()
    }

    // 统计快照（对齐 Python get_stats）
    public func getStats(): (Int64, Int64, Int64, Float64, Float64, Float64) {
        // 返回 (total, completed, failed, elapsed, successRate%, speed)
        synchronized(mtx) {
            let elapsed = elapsedSecondsLocked()
            let processed = completed + failed
            let effectiveTotal = if (totalTasks > processed) { totalTasks } else { processed }
            let rate = if (effectiveTotal > 0) { (Float64(completed) / Float64(effectiveTotal)) * 100.0 } else { 0.0 }
            let speed = if (elapsed > 0.0 && completed > 0) { Float64(completed) / elapsed } else { 0.0 }
            (effectiveTotal, completed, failed, elapsed, rate, speed)
        }
    }

    public func totalRetriesCount(): Int64 {
        synchronized(mtx) {
            totalRetries
        }
    }

    private func elapsedSecondsLocked(): Float64 {
        match (startTime) {
            case Some(t0) =>
                let now = MonoTime.now()
                let dur = now - t0
                Float64(dur.toMilliseconds()) / 1000.0
            case None => 0.0
        }
    }

    // 节流重绘（100ms）；统计计算在锁外做布局
    private func updateDisplay(): Unit {
        if (!render) {
            return
        }
        var should = false
        synchronized(mtx) {
            let now = MonoTime.now()
            let dur = now - lastPaint
            if (dur.toMilliseconds() >= 100) {
                lastPaint = now
                should = true
            }
        }
        if (!should) {
            return
        }
        renderLine()
    }

    // 立即重绘（供测试）
    public func renderLine(): Unit {
        let (total, done, fail, elapsed, _, speed) = getStats()
        let processed = done + fail
        let remaining = if (total > processed) { total - processed } else { 0 }
        let eta = if (remaining > 0 && speed > 0.0) { Float64(remaining) / speed } else { 0.0 }
        var currentName: Option<String> = None
        synchronized(mtx) {
            match (currentTask) {
                case Some(id) =>
                    match (taskInfos.get(id)) {
                        case Some(info) =>
                            match (info.state) {
                                case TaskState.Running => currentName = Some(info.name)
                                case _ => ()
                            }
                        case None => ()
                    }
                case None => ()
            }
        }
        let dashboard = TaskDashboardLayout(total, done, fail, currentName, speed, elapsed, eta)
        let line = dashboard.toPlain().replace("\n", " ")
        print("\r${truncateDisplay(line, 118)}")
        synchronized(mtx) {
            printed = true
        }
    }
}
