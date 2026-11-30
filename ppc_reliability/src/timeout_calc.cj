package ppc_reliability

/*
 * 超时计算器（M2 / T2.3）。
 *
 * 对齐 Python: src/timeout/calculator.py + history.py + heuristics.py。
 *  - TimeoutConfig：四模式（fixed/complexity/history/hybrid）+ 上下限
 *  - TimeoutHistory：近窗记录（JSON 持久化，读写往返一致）
 *  - TimeoutCalculator：calculate(record) 计算建议超时；recordResult 回灌历史
 * 冷启动（无历史）回退 complexity 估算（fallback 原则）。
 */

import std.collection.ArrayList
import std.fs.File
import std.fs.exists
import std.fs.removeIfExists
import std.sync.ReentrantMutex
import std.convert.Parsable
import std.time.DateTime

// ============================ 配置 ============================

public enum TimeoutMode {
    | Fixed
    | Complexity
    | History
    | Hybrid

    public func name(): String {
        match (this) {
            case Fixed => "fixed"
            case Complexity => "complexity"
            case History => "history"
            case Hybrid => "hybrid"
        }
    }

    public static func fromName(s: String): Option<TimeoutMode> {
        if (s == "fixed") {
            return Some(Fixed)
        }
        if (s == "complexity") {
            return Some(Complexity)
        }
        if (s == "history") {
            return Some(History)
        }
        if (s == "hybrid") {
            return Some(Hybrid)
        }
        return None
    }
}

public class TimeoutConfig {
    public var mode: TimeoutMode = TimeoutMode.Hybrid
    public var fixedTimeoutMs: Float64 = 30000.0
    public var minTimeoutMs: Float64 = 5000.0
    public var maxTimeoutMs: Float64 = 300000.0
    // complexity：perUnitMs × 单位数 + baseMs
    public var baseMs: Float64 = 3000.0
    public var perUnitMs: Float64 = 500.0
    // history：P95 × multiplier
    public var percentileMultiplier: Float64 = 1.5
    // hybrid：max(complexity, history) 或加权
    public var hybridWeightHistory: Float64 = 0.7

    public init() {}
}

// ============================ 历史 ============================

public struct RequestRecord {
    public let operation: String
    public let durationMs: Float64
    public let success: Bool
    public let timestampMs: Int64

    init(operation: String, durationMs: Float64, success: Bool, timestampMs: Int64) {
        this.operation = operation
        this.durationMs = durationMs
        this.success = success
        this.timestampMs = timestampMs
    }
}

public struct TimeoutStatistics {
    public var count: Int64 = 0
    public var avgMs: Float64 = 0.0
    public var minMs: Float64 = 0.0
    public var maxMs: Float64 = 0.0
    public var p95Ms: Float64 = 0.0
    public var successRate: Float64 = 0.0
}

/*
 * 超时历史（对齐 TimeoutHistory：近窗 + JSON 持久化）。
 * 线程安全；load/save 往返一致。
 */
public class TimeoutHistory {
    private let mtx = ReentrantMutex()
    private let maxRecords: Int64
    private var records = ArrayList<RequestRecord>()
    private var timeouts: Int64 = 0

    public init(maxRecords!: Int64 = 100) {
        this.maxRecords = maxRecords
    }

    // 记录一次结果（超窗丢弃最老）
    public func add(r: RequestRecord): Unit {
        synchronized(mtx) {
            records.add(r)
            while (records.size > maxRecords) {
                records.remove(at: 0)
            }
        }
    }

    public func recordTimeout(): Unit {
        synchronized(mtx) {
            timeouts += 1
        }
    }

    public func recentTimeoutCount(): Int64 {
        synchronized(mtx) {
            timeouts
        }
    }

    // 按操作名过滤的成功样本
    public func durationsFor(operation: String): ArrayList<Float64> {
        synchronized(mtx) {
            let out = ArrayList<Float64>()
            for (r in records) {
                if (r.operation == operation && r.success) {
                    out.add(r.durationMs)
                }
            }
            out
        }
    }

    public func allDurations(): ArrayList<Float64> {
        synchronized(mtx) {
            let out = ArrayList<Float64>()
            for (r in records) {
                out.add(r.durationMs)
            }
            out
        }
    }

    public func stats(): TimeoutStatistics {
        synchronized(mtx) {
            var st = TimeoutStatistics()
            let ds = allDurations()
            if (ds.size == 0) {
                return st
            }
            var sum = 0.0
            var mn = ds[0]
            var mx = ds[0]
            var okCount = 0
            for (r in records) {
                if (r.success) {
                    okCount += 1
                }
            }
            for (d in ds) {
                sum += d
                if (d < mn) {
                    mn = d
                }
                if (d > mx) {
                    mx = d
                }
            }
            st.count = ds.size
            st.avgMs = sum / Float64(ds.size)
            st.minMs = mn
            st.maxMs = mx
            st.p95Ms = percentileSorted(sortAsc(ds), 0.95)
            st.successRate = Float64(okCount) / Float64(ds.size)
            st
        }
    }

    // JSON 持久化（对齐 history.py 的 JSON 存档；格式：行式 records）
    public func save(path: String): Unit {
        synchronized(mtx) {
            var sb = StringBuilder()
            sb.append("{\"records\":[")
            var first = true
            for (r in records) {
                if (!first) {
                    sb.append(",")
                }
                let okNum = if (r.success) { 1 } else { 0 }
                sb.append("{\"op\":")
                sb.append(jsonQuote(r.operation))
                sb.append(",\"dur\":${r.durationMs},\"ok\":${okNum},\"ts\":${r.timestampMs}}")
                first = false
            }
            sb.append("],\"timeouts\":${timeouts}}")
            removeIfExists(path)
            let f = File.create(path)
            try {
                f.write(sb.toString().toArray())
            } finally {
                f.close()
            }
        }
    }

    public func load(path: String): Unit {
        if (!exists(path)) {
            return
        }
        let text = String.fromUtf8(File.readFrom(path))
        synchronized(mtx) {
            records.clear()
            timeouts = 0
            // 轻量解析（无外部 JSON 依赖）：抽取 record 对象
            for (r in parseRecordObjects(text)) {
                records.add(r)
            }
            let toIdx = text.indexOf("\"timeouts\":")
            if (toIdx.isSome()) {
                let rest = text[(toIdx.getOrThrow() + 11)..text.size]
                var num = StringBuilder()
                for (r in rest.toRuneArray()) {
                    if (r >= r'0' && r <= r'9') {
                        num.append(r)
                    } else {
                        break
                    }
                }
                if (num.toString().size > 0) {
                    timeouts = Int64.parse(num.toString())
                }
            }
        }
    }

    public func size(): Int64 {
        synchronized(mtx) {
            records.size
        }
    }

    public func clear(): Unit {
        synchronized(mtx) {
            records.clear()
            timeouts = 0
        }
    }
}

func extractJsonStrField(obj: String, key: String): Option<String> {
    let marker = "\"${key}\":\""
    match (obj.indexOf(marker)) {
        case Some(i) =>
            let rest = obj[(i + marker.size)..obj.size]
            var sb = StringBuilder()
            for (r in rest.toRuneArray()) {
                if (r == r'"') {
                    break
                }
                sb.append(r)
            }
            return Some(sb.toString())
        case None => None
    }
}

func extractJsonNumField(obj: String, key: String): Option<Float64> {
    let marker = "\"${key}\":"
    match (obj.indexOf(marker)) {
        case Some(i) =>
            let rest = obj[(i + marker.size)..obj.size]
            var sb = StringBuilder()
            var seenDigit = false
            for (r in rest.toRuneArray()) {
                if ((r >= r'0' && r <= r'9') || r == r'.' || r == r'-') {
                    sb.append(r)
                    seenDigit = true
                } else {
                    break
                }
            }
            if (seenDigit) {
                return Some(Float64.parse(sb.toString()))
            }
            return None
        case None => None
    }
}

func jsonQuote(s: String): String {
    let escaped = s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")
    "\"${escaped}\""
}

func sortAsc(list: ArrayList<Float64>): ArrayList<Float64> {
    let out = ArrayList<Float64>()
    for (v in list) {
        out.add(v)
    }
    var i = 1
    while (i < out.size) {
        var j = i
        while (j > 0 && out[j - 1] > out[j]) {
            let t = out[j - 1]
            out[j - 1] = out[j]
            out[j] = t
            j -= 1
        }
        i += 1
    }
    out
}

func percentileSorted(sorted: ArrayList<Float64>, p: Float64): Float64 {
    if (sorted.size == 0) {
        return 0.0
    }
    let rank = p * Float64(sorted.size - 1)
    let lo = Int64(rank)
    let hi = if (lo + 1 < sorted.size) { lo + 1 } else { lo }
    let frac = rank - Float64(lo)
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

// ============================ 计算器 ============================

public struct TimeoutResult {
    public let timeoutMs: Float64
    public let mode: TimeoutMode
    public let usedHistory: Bool

    init(timeoutMs: Float64, mode: TimeoutMode, usedHistory: Bool) {
        this.timeoutMs = timeoutMs
        this.mode = mode
        this.usedHistory = usedHistory
    }
}

public class TimeoutCalculator {
    private let mtx = ReentrantMutex()
    private let config: TimeoutConfig
    private let history: TimeoutHistory

    public init(config!: TimeoutConfig = TimeoutConfig(),
        history!: TimeoutHistory = TimeoutHistory()) {
        this.config = config
        this.history = history
    }

    /*
     * 计算建议超时（对齐 calculate）。
     * units：工作量单位（如文本段数）。
     */
    public func calculate(operation: String, units!: Int64 = 1): TimeoutResult {
        synchronized(mtx) {
            match (config.mode) {
                case TimeoutMode.Fixed =>
                    TimeoutResult(clamp(config.fixedTimeoutMs), TimeoutMode.Fixed, false)
                case TimeoutMode.Complexity =>
                    TimeoutResult(clamp(calculateComplexity(units)), TimeoutMode.Complexity, false)
                case TimeoutMode.History =>
                    let (t, used) = calculateHistory(operation)
                    TimeoutResult(clamp(t), TimeoutMode.History, used)
                case TimeoutMode.Hybrid =>
                    let complexityT = calculateComplexity(units)
                    let (historyT, used) = calculateHistory(operation)
                    // 混合：有权重偏向历史；无历史回退 complexity（fallback）
                    let t = if (used) {
                        complexityT * (1.0 - config.hybridWeightHistory) +
                            historyT * config.hybridWeightHistory
                    } else {
                        complexityT
                    }
                    TimeoutResult(clamp(t), TimeoutMode.Hybrid, used)
            }
        }
    }

    // 记录实际结果（对齐 record_result）
    public func recordResult(operation: String, durationMs: Float64, success: Bool): Unit {
        synchronized(mtx) {
            history.add(RequestRecord(operation, durationMs, success,
                Int64(DateTime.nowUTC().toUnixTimeStamp().toMilliseconds())))
        }
    }

    public func recordTimeout(): Unit {
        synchronized(mtx) {
            history.recordTimeout()
        }
    }

    public func getHistory(): TimeoutHistory {
        history
    }

    public func reset(): Unit {
        synchronized(mtx) {
            history.clear()
        }
    }

    private func calculateComplexity(units: Int64): Float64 {
        config.baseMs + config.perUnitMs * Float64(units)
    }

    // 返回 (超时, 是否有历史)
    private func calculateHistory(operation: String): (Float64, Bool) {
        let ds = history.durationsFor(operation)
        if (ds.size < 3) {
            return (0.0, false) // 样本不足 → 冷启动回退
        }
        let sorted = sortAsc(ds)
        let p95 = percentileSorted(sorted, 0.95)
        (p95 * config.percentileMultiplier, true)
    }

    private func clamp(t: Float64): Float64 {
        if (t < config.minTimeoutMs) {
            return config.minTimeoutMs
        }
        if (t > config.maxTimeoutMs) {
            return config.maxTimeoutMs
        }
        t
    }
}

// ============================ 便捷入口（对齐 get_calculator / calculate_timeout） ============================

public func calculateTimeout(operation: String, units!: Int64 = 1,
    config!: TimeoutConfig = TimeoutConfig()): Float64 {
    let calc = TimeoutCalculator(config: config)
    calc.calculate(operation, units: units).timeoutMs
}

// 解析 records 数组文本到 records 列表（load 的辅助）
func parseRecordObjects(text: String): ArrayList<RequestRecord> {
    let out = ArrayList<RequestRecord>()
    var idx = 0
    while (true) {
        let start = text.indexOf("{\"op\":", idx)
        if (start.isNone()) {
            break
        }
        let s = start.getOrThrow()
        let end = text.indexOf("}", s)
        if (end.isNone()) {
            break
        }
        let e = end.getOrThrow()
        let obj = text[(s + 1)..e]
        let op = extractJsonStrField(obj, "op")
        let dur = extractJsonNumField(obj, "dur")
        let ok = extractJsonNumField(obj, "ok")
        if (op.isSome() && dur.isSome() && ok.isSome()) {
            var ts = 0.0
            match (extractJsonNumField(obj, "ts")) {
                case Some(t) => ts = t
                case None => ()
            }
            out.add(RequestRecord(op.getOrThrow(), dur.getOrThrow(),
                ok.getOrThrow() == 1.0, Int64(ts)))
        }
        idx = e + 1
    }
    out
}
