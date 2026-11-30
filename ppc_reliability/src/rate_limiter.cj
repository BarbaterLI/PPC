package ppc_reliability

/*
 * 限流器（M2 / T2.2）。
 *
 * 对齐 Python: src/reliability/rate_limiter.py。
 *  - TokenBucketRateLimiter：令牌桶（容量 + 速率 + 按需补充 + 阻塞 acquire / tryAcquire）
 *  - SlidingWindowRateLimiter：滑动窗口（请求数 + 窗口秒）
 *  - RateLimitResult：获准与否 + 等待时间 + 当前速率
 *  - getStats：统计快照（供指标上报）
 * 线程安全（ReentrantMutex）；acquire 阻塞采用分片睡眠避免长睡失锁。
 */

import std.collection.ArrayList
import std.sync.ReentrantMutex
import std.time.DateTime

public struct RateLimitResult {
    public let allowed: Bool
    public let waitTime: Float64   // 需等待秒数
    public let currentRate: Float64

    init(allowed: Bool, waitTime: Float64, currentRate: Float64) {
        this.allowed = allowed
        this.waitTime = waitTime
        this.currentRate = currentRate
    }
}

func nowSecRel(): Float64 {
    Float64(DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()) / 1000.0
}

// ============================ 令牌桶 ============================

public class TokenBucketRateLimiter {
    private let mtx = ReentrantMutex()
    private let capacity: Float64
    private var refillRate: Float64 // tokens/sec
    private var tokens: Float64
    private var lastRefill: Float64
    private var totalGranted: Int64 = 0
    private var totalRejected: Int64 = 0

    public init(capacity!: Float64 = 10.0, refillRate!: Float64 = 1.0) {
        this.capacity = capacity
        this.refillRate = refillRate
        this.tokens = capacity
        this.lastRefill = nowSecRel()
    }

    private func refillLocked(): Unit {
        let now = nowSecRel()
        let elapsed = now - lastRefill
        if (elapsed > 0.0) {
            tokens += elapsed * refillRate
            if (tokens > capacity) {
                tokens = capacity
            }
            lastRefill = now
        }
    }

    private func waitTimeLocked(n: Float64): Float64 {
        if (tokens >= n) {
            return 0.0
        }
        (n - tokens) / refillRate
    }

    // 非阻塞尝试（对齐 try_acquire）
    public func tryAcquire(n!: Int64 = 1): RateLimitResult {
        synchronized(mtx) {
            refillLocked()
            if (tokens >= Float64(n)) {
                tokens -= Float64(n)
                totalGranted += 1
                return RateLimitResult(true, 0.0, currentRateLocked())
            }
            totalRejected += 1
            RateLimitResult(false, waitTimeLocked(Float64(n)), currentRateLocked())
        }
    }

    // 阻塞获取（对齐 acquire：等待到令牌可用；分片睡眠避免长锁）
    public func acquire(n!: Int64 = 1): RateLimitResult {
        var guardCount = 0
        while (true) {
            var wait = 0.0
            var ok = false
            synchronized(mtx) {
                refillLocked()
                if (tokens >= Float64(n)) {
                    tokens -= Float64(n)
                    totalGranted += 1
                    ok = true
                } else {
                    wait = waitTimeLocked(Float64(n))
                }
            }
            if (ok) {
                var rate0 = 0.0
                synchronized(mtx) {
                    rate0 = currentRateLocked()
                }
                return RateLimitResult(true, 0.0, rate0)
            }
            // 防御：异常参数下不死循环
            guardCount += 1
            if (guardCount > 100000) {
                var rate1 = 0.0
                synchronized(mtx) {
                    totalRejected += 1
                    rate1 = currentRateLocked()
                }
                return RateLimitResult(false, wait, rate1)
            }
            sleepMsRel(if (wait > 0.005) { wait * 0.5 } else { 0.001 })
        }
        throw IllegalStateException("acquire: unreachable")
    }

    private func currentRateLocked(): Float64 {
        refillRate
    }

    // 动态调整速率（自适应限流用；同步刷新补充水位）
    public func setRate(newRate: Float64): Unit {
        synchronized(mtx) {
            refillLocked()
            refillRate = newRate
        }
    }

    public func reset(): Unit {
        synchronized(mtx) {
            tokens = capacity
            lastRefill = nowSecRel()
        }
    }

    // (capacity, rate, tokens, granted, rejected)
    public func getStats(): (Float64, Float64, Float64, Int64, Int64) {
        synchronized(mtx) {
            refillLocked()
            (capacity, refillRate, tokens, totalGranted, totalRejected)
        }
    }
}

// ============================ 滑动窗口 ============================

public class SlidingWindowRateLimiter {
    private let mtx = ReentrantMutex()
    private let maxRequests: Int64
    private let windowSize: Float64 // 秒
    private var timestamps = ArrayList<Float64>()
    private var totalGranted: Int64 = 0
    private var totalRejected: Int64 = 0

    public init(maxRequests!: Int64 = 100, windowSize!: Float64 = 1.0) {
        this.maxRequests = maxRequests
        this.windowSize = windowSize
    }

    private func cleanupLocked(): Unit {
        let cutoff = nowSecRel() - windowSize
        // 删除超窗时间戳（保持有序，从头删）
        while (timestamps.size > 0 && timestamps[0] <= cutoff) {
            timestamps.remove(at: 0)
        }
    }

    private func currentRateLocked(): Float64 {
        Float64(timestamps.size) / windowSize
    }

    public func tryAcquire(): RateLimitResult {
        synchronized(mtx) {
            cleanupLocked()
            if (timestamps.size < maxRequests) {
                timestamps.add(nowSecRel())
                totalGranted += 1
                return RateLimitResult(true, 0.0, currentRateLocked())
            }
            // 需等待最早时间戳滑出窗口
            var wait = 0.0
            if (timestamps.size > 0) {
                wait = timestamps[0] + windowSize - nowSecRel()
                if (wait < 0.0) {
                    wait = 0.0
                }
            }
            totalRejected += 1
            RateLimitResult(false, wait, currentRateLocked())
        }
    }

    public func acquire(): RateLimitResult {
        var guardCount = 0
        while (true) {
            var wait = 0.0
            var ok = false
            var rate = 0.0
            synchronized(mtx) {
                cleanupLocked()
                rate = currentRateLocked()
                if (timestamps.size < maxRequests) {
                    timestamps.add(nowSecRel())
                    totalGranted += 1
                    ok = true
                } else if (timestamps.size > 0) {
                    wait = timestamps[0] + windowSize - nowSecRel()
                    if (wait < 0.0) {
                        wait = 0.0
                    }
                }
            }
            if (ok) {
                return RateLimitResult(true, 0.0, rate)
            }
            guardCount += 1
            if (guardCount > 100000) {
                return RateLimitResult(false, wait, rate)
            }
            sleepMsRel(if (wait > 0.005) { wait * 0.5 } else { 0.001 })
        }
        throw IllegalStateException("acquire: unreachable")
    }

    public func reset(): Unit {
        synchronized(mtx) {
            timestamps.clear()
        }
    }

    // (maxRequests, windowSize, inWindow, granted, rejected)
    public func getStats(): (Int64, Float64, Int64, Int64, Int64) {
        synchronized(mtx) {
            cleanupLocked()
            (maxRequests, windowSize, timestamps.size, totalGranted, totalRejected)
        }
    }
}

// ============================ 自适应限流 ============================

/*
 * 自适应降速（对齐 Python AdaptiveRateLimiter 的核心语义）：
 * 连续失败 → 周期翻倍（降速）；成功 → 周期逐步恢复。
 * 底层为令牌桶：调整 refillRate 实现"周期"变化。
 */
public class AdaptiveRateLimiter {
    private let mtx = ReentrantMutex()
    private let bucket: TokenBucketRateLimiter
    private let minRate: Float64
    private let maxRate: Float64
    private var currentRate: Float64
    private var consecutiveFailures: Int64 = 0

    public init(minRate!: Float64 = 0.1, maxRate!: Float64 = 5.0, capacity!: Float64 = 4.0) {
        this.minRate = minRate
        this.maxRate = maxRate
        this.currentRate = maxRate
        this.bucket = TokenBucketRateLimiter(capacity: capacity, refillRate: maxRate)
    }

    public func tryAcquire(): RateLimitResult {
        bucket.tryAcquire()
    }

    public func acquire(): RateLimitResult {
        bucket.acquire()
    }

    // 成功上报：恢复 10%
    public func reportSuccess(): Unit {
        synchronized(mtx) {
            consecutiveFailures = 0
            currentRate = currentRate * 1.1
            if (currentRate > maxRate) {
                currentRate = maxRate
            }
            bucket.setRate(currentRate)
        }
    }

    // 失败上报：降速 50%（下限 minRate）
    public func reportFailure(): Unit {
        synchronized(mtx) {
            consecutiveFailures += 1
            currentRate = currentRate * 0.5
            if (currentRate < minRate) {
                currentRate = minRate
            }
            bucket.setRate(currentRate)
        }
    }

    public func rate(): Float64 {
        synchronized(mtx) {
            currentRate
        }
    }

    public func failures(): Int64 {
        synchronized(mtx) {
            consecutiveFailures
        }
    }
}
