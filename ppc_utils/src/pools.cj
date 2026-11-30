package ppc_utils
import std.collection.ArrayList
import std.sync.{Mutex, Semaphore}

/*
 * 对象池 / 性能统计 / 环形缓冲 / 内存监控 —— 对齐 Python src/utils/core.py
 * MemoryMonitor 适配：Python tracemalloc 无仓颉对应物，改读 /proc/self/status
 * 的 VmRSS（常驻内存）；GC 触发计数保留但不再显式 collect（仓颉 GC 自动）。
 */

func poolStats(created: Int64, reused: Int64, poolSize: Int64, maxSize: Int64): PoolStats {
    let total = created + reused
    let reuseRate = if (total > 0) { Float64(reused) / Float64(total) } else { 0.0 }
    return PoolStats(created, reused, poolSize, maxSize, reuseRate)
}

public struct PoolStats {
    public let created: Int64
    public let reused: Int64
    public let poolSize: Int64
    public let maxSize: Int64
    public let reuseRate: Float64
    public init(created: Int64, reused: Int64, poolSize: Int64, maxSize: Int64, reuseRate: Float64) {
        this.created = created
        this.reused = reused
        this.poolSize = poolSize
        this.maxSize = maxSize
        this.reuseRate = reuseRate
    }
}

/// 通用对象池：Mutex + ArrayList 栈式复用（对齐 Python ObjectPool）
public class ObjectPool<T> {
    private let factory: () -> T
    private let maxSize: Int64
    private let mtx = Mutex()
    private let pool = ArrayList<T>([])
    private var createdCount = 0
    private var reusedCount = 0

    public init(factory: () -> T, maxSize!: Int64 = 100) {
        this.factory = factory
        this.maxSize = maxSize
    }

    public func get(): T {
        synchronized (mtx) {
            if (pool.size > 0) {
                let obj = pool.remove(at: pool.size - 1)
                reusedCount += 1
                return obj
            }
            createdCount += 1
        }
        return factory()
    }

    public func put(obj: T): Unit {
        synchronized (mtx) {
            if (Int64(pool.size) < maxSize) {
                pool.add(obj)
            }
        }
    }

    public func clear(): Unit {
        synchronized (mtx) {
            pool.clear()
        }
    }

    public func getStats(): PoolStats {
        synchronized (mtx) {
            return poolStats(createdCount, reusedCount, Int64(pool.size), maxSize)
        }
    }
}

/// 环形缓冲（对齐 Python CircularBuffer）
public class CircularBuffer<T> {
    public let maxSize: Int64
    private let mtx = Mutex()
    private var buffer = ArrayList<T>([])

    public init(maxSize!: Int64 = 1000) {
        this.maxSize = maxSize
    }

    public func append(item: T): Unit {
        synchronized (mtx) {
            buffer.add(item)
            if (Int64(buffer.size) > maxSize) {
                buffer.remove(at: 0)
            }
        }
    }

    public func getAll(): ArrayList<T> {
        synchronized (mtx) {
            let out = ArrayList<T>([])
            for (i in buffer) {
                out.add(i)
            }
            return out
        }
    }

    public func getRecent(count: Int64): ArrayList<T> {
        synchronized (mtx) {
            let n = buffer.size
            let start = if (count >= n) { 0 } else { n - Int64(count) }
            let out = ArrayList<T>([])
            for (i in Int64(start)..Int64(n)) {
                out.add(buffer[i])
            }
            return out
        }
    }

    public func clear(): Unit {
        synchronized (mtx) {
            buffer.clear()
        }
    }

    public func size(): Int64 {
        synchronized (mtx) {
            return Int64(buffer.size)
        }
    }

    public func isFull(): Bool {
        synchronized (mtx) {
            return Int64(buffer.size) >= maxSize
        }
    }
}

/// 性能统计（对齐 Python PerformanceStats）
public class PerformanceStats {
    private let mtx = Mutex()
    private var totalTasks = 0
    private var successfulTasks = 0
    private var failedTasks = 0
    private var totalProcessingTime = 0.0
    private var peakMemoryMb = 0.0
    private var avgProcessingTime = 0.0
    private var throughputPerHour = 0.0

    public init() {}

    public func updateSuccess(duration: Float64): Unit {
        synchronized (mtx) {
            totalTasks += 1
            successfulTasks += 1
            totalProcessingTime += duration
            recalculate()
        }
    }

    public func updateFailure(): Unit {
        synchronized (mtx) {
            totalTasks += 1
            failedTasks += 1
            recalculate()
        }
    }

    private func recalculate(): Unit {
        if (successfulTasks > 0) {
            avgProcessingTime = totalProcessingTime / Float64(successfulTasks)
            throughputPerHour = 3600.0 / avgProcessingTime
        } else {
            avgProcessingTime = 0.0
            throughputPerHour = 0.0
        }
    }

    public func getSuccessRate(): Float64 {
        synchronized (mtx) {
            if (totalTasks == 0) {
                return 0.0
            }
            return Float64(successfulTasks) / Float64(totalTasks) * 100.0
        }
    }

    public func setPeakMemoryIfHigher(mb: Float64): Unit {
        synchronized (mtx) {
            if (mb > peakMemoryMb) {
                peakMemoryMb = mb
            }
        }
    }

    public func snapshot(): PerfSnapshot {
        synchronized (mtx) {
            return PerfSnapshot(
                totalTasks, successfulTasks, failedTasks,
                totalProcessingTime, peakMemoryMb, avgProcessingTime,
                throughputPerHour, getSuccessRate())
        }
    }
}

public struct PerfSnapshot {
    public let totalTasks: Int64
    public let successfulTasks: Int64
    public let failedTasks: Int64
    public let totalProcessingTime: Float64
    public let peakMemoryMb: Float64
    public let avgProcessingTime: Float64
    public let throughputPerHour: Float64
    public let successRate: Float64
    public init(totalTasks: Int64, successfulTasks: Int64, failedTasks: Int64,
            totalProcessingTime: Float64, peakMemoryMb: Float64,
            avgProcessingTime: Float64, throughputPerHour: Float64, successRate: Float64) {
        this.totalTasks = totalTasks
        this.successfulTasks = successfulTasks
        this.failedTasks = failedTasks
        this.totalProcessingTime = totalProcessingTime
        this.peakMemoryMb = peakMemoryMb
        this.avgProcessingTime = avgProcessingTime
        this.throughputPerHour = throughputPerHour
        this.successRate = successRate
    }
}

/// 内存监控：RSS 版（读 /proc/self/status VmRSS）。
/// 仓颉 GC 自主调度，checkMemory 超阈值时仅记录并返回 true（不显式 collect）。
public class MemoryMonitor {
    public let thresholdBytes: Int64
    private let mtx = Mutex()
    private var peakUsageBytes = 0
    private var checkCount = 0
    private var gcTriggered = 0

    public init(thresholdMb!: Int64 = 768) {
        this.thresholdBytes = thresholdMb * 1024 * 1024
    }

    /// 读取当前 RSS（字节）。读不到 /proc 时返回 0。
    public static func currentRssBytes(): Int64 {
        if (let Some(status) <- readTextFileQuietly("/proc/self/status")) {
            for (line in status.split("\n")) {
                if (line.startsWith("VmRSS:")) {
                    // 形如 "VmRSS:\t  12345 kB"：取最后一个纯数字 token
                    let norm = line.replace("\t", " ")
                    let parts = norm.split(" ")
                    var kbVal: ?Int64 = None
                    for (p in parts) {
                        match (parseI64(p)) {
                            case Some(v) => kbVal = Some(v)
                            case None => ()
                        }
                    }
                    match (kbVal) {
                        case Some(kb) => return kb * 1024
                        case None => ()
                    }
                }
            }
        }
        return 0
    }

    public func checkMemory(): Bool {
        let current = MemoryMonitor.currentRssBytes()
        if (current <= 0) {
            return false
        }
        var triggered = 0
        synchronized (mtx) {
            checkCount += 1
            if (current > peakUsageBytes) {
                peakUsageBytes = current
            }
            if (current > thresholdBytes) {
                gcTriggered += 1
                triggered = gcTriggered
            }
        }
        return triggered > 0
    }

    public func isMemoryPressure(): Bool {
        let current = MemoryMonitor.currentRssBytes()
        if (current <= 0) {
            return false
        }
        return current > thresholdBytes * 4 / 5 // 0.8 阈值
    }

    public func getStats(): MemoryStats {
        synchronized (mtx) {
            return MemoryStats(
                Float64(MemoryMonitor.currentRssBytes()) / 1048576.0,
                Float64(peakUsageBytes) / 1048576.0,
                Float64(thresholdBytes) / 1048576.0,
                Int64(checkCount),
                Int64(gcTriggered))
        }
    }
}

public struct MemoryStats {
    public let currentMb: Float64
    public let peakMb: Float64
    public let thresholdMb: Float64
    public let checkCount: Int64
    public let gcTriggered: Int64
    public init(currentMb: Float64, peakMb: Float64, thresholdMb: Float64,
            checkCount: Int64, gcTriggered: Int64) {
        this.currentMb = currentMb
        this.peakMb = peakMb
        this.thresholdMb = thresholdMb
        this.checkCount = checkCount
        this.gcTriggered = gcTriggered
    }
}
