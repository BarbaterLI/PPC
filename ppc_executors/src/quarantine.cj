package ppc_executors

/*
 * 失败隔离队列（M3 / T3.6）。
 *
 * 对齐 Python: src/executors/quarantine.py。
 *  - QuarantinedTask：失败任务（错误、次数、隔离时间）
 *  - QuarantineQueue：延迟窗口内不重复入队（防失败风暴）；
 *    窗口过后可重试（恢复路径）；统计可上报
 */

import std.collection.ArrayList
import std.sync.ReentrantMutex
import std.time.DateTime

public struct QuarantinedTask {
    public let taskId: String
    public let inputFile: String
    public var error: Option<String>
    public var attempts: Int64
    public var quarantinedAtMs: Int64

    public init(taskId: String, inputFile: String, error: Option<String>,
        attempts: Int64, quarantinedAtMs: Int64) {
        this.taskId = taskId
        this.inputFile = inputFile
        this.error = error
        this.attempts = attempts
        this.quarantinedAtMs = quarantinedAtMs
    }
}

public struct QuarantineStats {
    public var totalQuarantined: Int64 = 0
    public var active: Int64 = 0
    public var released: Int64 = 0
    public var retried: Int64 = 0
}

public class QuarantineQueue {
    private let mtx = ReentrantMutex()
    private let delaySec: Float64
    private var tasks = ArrayList<QuarantinedTask>()
    private var totalQuarantined = 0
    private var released = 0
    private var retried = 0

    public init(delay!: Float64 = 300.0) {
        this.delaySec = delay
    }

    private func nowMsQ(): Int64 {
        DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()
    }

    // 入隔离区（记录/刷新失败信息）
    public func quarantine(taskId: String, inputFile: String, error: String, attempts: Int64): Unit {
        synchronized(mtx) {
            totalQuarantined += 1
            // 已在隔离区 → 刷新
            for (i in 0..tasks.size) {
                if (tasks[i].taskId == taskId) {
                    var t = tasks[i]
                    t.error = Some(error)
                    t.attempts = attempts
                    t.quarantinedAtMs = nowMsQ()
                    tasks[i] = t
                    return
                }
            }
            tasks.add(QuarantinedTask(taskId, inputFile, Some(error), attempts, nowMsQ()))
        }
    }

    // 是否处于隔离期（延迟窗口内）
    public func isQuarantined(taskId: String): Bool {
        synchronized(mtx) {
            for (t in tasks) {
                if (t.taskId == taskId) {
                    let elapsed = Float64(nowMsQ() - t.quarantinedAtMs) / 1000.0
                    return elapsed < this.delaySec
                }
            }
            false
        }
    }

    // 取出全部可重试任务（窗口已过），并从隔离区移除
    public func releaseReady(): ArrayList<QuarantinedTask> {
        synchronized(mtx) {
            let out = ArrayList<QuarantinedTask>()
            var keep = ArrayList<QuarantinedTask>()
            for (t in tasks) {
                let elapsed = Float64(nowMsQ() - t.quarantinedAtMs) / 1000.0
                if (elapsed >= this.delaySec) {
                    out.add(t)
                    released += 1
                } else {
                    keep.add(t)
                }
            }
            tasks = keep
            out
        }
    }

    // 显式移除（任务成功后调用）
    public func remove(taskId: String): Unit {
        synchronized(mtx) {
            var i = 0
            while (i < tasks.size) {
                if (tasks[i].taskId == taskId) {
                    tasks.remove(at: i)
                } else {
                    i += 1
                }
            }
        }
    }

    public func recordRetry(): Unit {
        synchronized(mtx) {
            retried += 1
        }
    }

    public func stats(): QuarantineStats {
        synchronized(mtx) {
            var st = QuarantineStats()
            st.totalQuarantined = totalQuarantined
            st.active = tasks.size
            st.released = released
            st.retried = retried
            st
        }
    }

    public func size(): Int64 {
        synchronized(mtx) {
            tasks.size
        }
    }
}
