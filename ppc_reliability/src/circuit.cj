package ppc_reliability

/*
 * 熔断器 —— 对齐 Python: src/reliability/circuit.py。
 *
 * 状态机：CLOSED → OPEN（多策略跳闸）→ HALF_OPEN（冷却结束）→ CLOSED（探活成功）。
 * 全部状态变更经单一互斥锁串行化（对应 Python 专用事件循环的单写者不变量）。
 * 支持半开金丝雀配额、滑动窗口计数衰减、排除异常、业务失败评估、回退。
 */

import std.collection.ArrayList
import std.math.trunc
import std.sync.Mutex
import std.time.DateTime

// ---------------- 枚举 ----------------

public enum CircuitState {
    | Closed | Open | HalfOpen
}

extend CircuitState <: Equatable<CircuitState> {
    public operator func ==(that: CircuitState): Bool {
        stateName(this) == stateName(that)
    }
}

func strategyName(s: TripStrategy): String {
    match (s) {
        case ErrorRate => "error_rate"
        case SlowCallRate => "slow_call_rate"
        case ConsecutiveFailures => "consecutive_failures"
        case Combined => "combined"
    }
}

extend TripStrategy <: Equatable<TripStrategy> {
    public operator func ==(that: TripStrategy): Bool {
        strategyName(this) == strategyName(that)
    }
}

func stateName(s: CircuitState): String {
    match (s) {
        case Closed => "closed"
        case Open => "open"
        case HalfOpen => "half_open"
    }
}

public enum TripStrategy {
    | ErrorRate | SlowCallRate | ConsecutiveFailures | Combined
}

// ---------------- 异常 ----------------

public class CircuitBreakerError <: Exception {
    public let breakerName: String
    public init(name: String, state: CircuitState) {
        super("Circuit breaker ${name} is ${stateName(state)}")
        this.breakerName = name
    }
}

// 业务失败（evaluate 返回 false 时计入失败统计）
public class BusinessFailureException <: Exception {
    public init(msg: String) {
        super(msg)
    }
}

// ---------------- 配置 ----------------

public class CircuitBreakerConfig {
    public var failureThreshold = 5 // 滑动窗口累计失败阈值（S1：独立触发条件）
    public var successThreshold = 2 // 半开恢复所需连续成功数
    public var timeoutMs = 60000.0 // OPEN 冷却时长（毫秒）
    public var failureRateThreshold = 0.5
    public var minimumCalls = 10
    public var halfOpenMaxCalls = 3
    public var slidingWindowSize = 100
    public var slowCallDurationThresholdMs = 30000.0
    public var slowCallRateThreshold = 0.8
    public var tripStrategy = TripStrategy.Combined
    public var consecutiveFailureThreshold = 5
    public var halfOpenCanaryRatio = 0.05 // 半开金丝雀探活比例（0.0-1.0）

    public init() {}
}

// ---------------- 统计 ----------------

public class CircuitBreakerStats {
    public var totalCalls = 0
    public var successfulCalls = 0
    public var failedCalls = 0
    public var rejectedCalls = 0
    public var stateChanges = 0
    public var consecutiveFailures = 0
    public var consecutiveSuccesses = 0
    public var lastFailureTimeMs = -1.0
    public var lastSuccessTimeMs = -1.0
    public var canaryAllowed = 0
    public var canaryRejected = 0

    public func failureRate(): Float64 {
        if (this.totalCalls == 0) {
            return 0.0
        }
        return Float64(this.failedCalls) / Float64(this.totalCalls)
    }
}

func nowMs(): Float64 {
    Float64(DateTime.nowUTC().toUnixTimeStamp().toMilliseconds())
}

func floorF(v: Float64): Float64 {
    let t = trunc(v)
    if (v < 0.0 && t != v) {
        return t - 1.0
    }
    return t
}

// Python round()（半偶）
func roundHalfEvenF(v: Float64): Int64 {
    let f = floorF(v)
    let frac = v - f
    if (frac > 0.5) {
        return Int64(f) + 1
    }
    if (frac < 0.5) {
        return Int64(f)
    }
    let i = Int64(f)
    if (i % 2 != 0) {
        return i + 1
    }
    return i
}

// ---------------- 半开限流器（金丝雀配额） ----------------

class HalfOpenLimiter {
    private var current = 0
    private var canaryRatioVal: Float64
    private let maxCalls: Int64
    private let mutex = Mutex()

    init(maxCalls: Int64, canaryRatio: Float64) {
        var r = canaryRatio
        if (r < 0.0) { r = 0.0 }
        if (r > 1.0) { r = 1.0 }
        this.maxCalls = maxCalls
        this.canaryRatioVal = r
    }

    func acquire(): Bool {
        this.mutex.lock()
        try {
            if (this.current >= this.maxCalls) {
                return false
            }
            if (this.canaryRatioVal <= 0.0) {
                return false // 0% 探活比例 = 不放任何探针
            }
            if (this.canaryRatioVal < 1.0) {
                var canaryWindow = roundHalfEvenF(Float64(this.maxCalls) * this.canaryRatioVal)
                if (canaryWindow < 1) {
                    canaryWindow = 1
                }
                if (this.current >= canaryWindow) {
                    return false
                }
            }
            this.current += 1
            return true
        } finally {
            this.mutex.unlock()
        }
    }

    func release(): Unit {
        this.mutex.lock()
        try {
            if (this.current > 0) {
                this.current -= 1
            }
        } finally {
            this.mutex.unlock()
        }
    }

    func reset(): Unit {
        this.mutex.lock()
        try {
            this.current = 0
        } finally {
            this.mutex.unlock()
        }
    }

    func currentCalls(): Int64 {
        this.mutex.lock()
        try {
            return this.current
        } finally {
            this.mutex.unlock()
        }
    }

    func setCanaryRatio(r: Float64): Unit {
        this.mutex.lock()
        try {
            var v = r
            if (v < 0.0) { v = 0.0 }
            if (v > 1.0) { v = 1.0 }
            this.canaryRatioVal = v
        } finally {
            this.mutex.unlock()
        }
    }

    func canaryRatio(): Float64 {
        this.mutex.lock()
        try {
            return this.canaryRatioVal
        } finally {
            this.mutex.unlock()
        }
    }
}

// ---------------- 滑动窗口计数（比例衰减模式） ----------------

class SlidingWindowCounter {
    private var successes = 0
    private var failures = 0
    private var slowCalls = 0
    private let windowSize: Int64
    private let mutex = Mutex()

    init(windowSize: Int64) {
        this.windowSize = windowSize
    }

    func recordSuccess(): Unit {
        this.mutex.lock()
        try {
            this.successes += 1
            this.cleanupLocked()
        } finally {
            this.mutex.unlock()
        }
    }

    func recordFailure(): Unit {
        this.mutex.lock()
        try {
            this.failures += 1
            this.cleanupLocked()
        } finally {
            this.mutex.unlock()
        }
    }

    func recordSlowCall(): Unit {
        this.mutex.lock()
        try {
            this.slowCalls += 1
            this.cleanupLocked()
        } finally {
            this.mutex.unlock()
        }
    }

    // 与 Python 一致：总数超窗时按比例衰减（须持锁调用）
    private func cleanupLocked(): Unit {
        let total = this.successes + this.failures
        if (this.windowSize > 0 && total > this.windowSize) {
            let scale = Float64(this.windowSize) / Float64(total)
            this.successes = roundHalfEvenF(Float64(this.successes) * scale)
            this.failures = roundHalfEvenF(Float64(this.failures) * scale)
            this.slowCalls = roundHalfEvenF(Float64(this.slowCalls) * scale)
        }
    }

    func counts(): (Int64, Int64, Int64) {
        this.mutex.lock()
        try {
            return (this.successes, this.failures, this.slowCalls)
        } finally {
            this.mutex.unlock()
        }
    }

    func failureRate(): Float64 {
        let (s, f, _) = this.counts()
        if (s + f == 0) {
            return 0.0
        }
        return Float64(f) / Float64(s + f)
    }

    func slowCallRate(): Float64 {
        let (s, f, slow) = this.counts()
        if (s + f == 0) {
            return 0.0
        }
        return Float64(slow) / Float64(s + f)
    }

    func totalCalls(): Int64 {
        let (s, f, _) = this.counts()
        return s + f
    }

    func failureCount(): Int64 {
        let (_, f, _) = this.counts()
        return f
    }

    func reset(): Unit {
        this.mutex.lock()
        try {
            this.successes = 0
            this.failures = 0
            this.slowCalls = 0
        } finally {
            this.mutex.unlock()
        }
    }
}

// ---------------- 熔断器 ----------------

public class CircuitBreaker {
    public let name: String
    public let config: CircuitBreakerConfig
    private var currentState = CircuitState.Closed
    private let statsData = CircuitBreakerStats()
    private let limiter: HalfOpenLimiter
    private var halfOpenSuccessCount = 0
    private let window: SlidingWindowCounter
    private let mutex = Mutex() // 串行化全部状态变更（单写者不变量）
    private let exclusions = ArrayList<(Exception) -> Bool>()

    public init(name: String, config!: CircuitBreakerConfig = CircuitBreakerConfig()) {
        this.name = name
        this.config = config
        this.limiter = HalfOpenLimiter(config.halfOpenMaxCalls, config.halfOpenCanaryRatio)
        this.window = SlidingWindowCounter(config.slidingWindowSize)
    }

    public func state(): CircuitState {
        this.mutex.lock()
        try {
            return this.currentState
        } finally {
            this.mutex.unlock()
        }
    }

    public func stats(): CircuitBreakerStats {
        this.mutex.lock()
        try {
            let s = CircuitBreakerStats()
            s.totalCalls = this.statsData.totalCalls
            s.successfulCalls = this.statsData.successfulCalls
            s.failedCalls = this.statsData.failedCalls
            s.rejectedCalls = this.statsData.rejectedCalls
            s.stateChanges = this.statsData.stateChanges
            s.consecutiveFailures = this.statsData.consecutiveFailures
            s.consecutiveSuccesses = this.statsData.consecutiveSuccesses
            s.lastFailureTimeMs = this.statsData.lastFailureTimeMs
            s.lastSuccessTimeMs = this.statsData.lastSuccessTimeMs
            s.canaryAllowed = this.statsData.canaryAllowed
            s.canaryRejected = this.statsData.canaryRejected
            return s
        } finally {
            this.mutex.unlock()
        }
    }

    // 排除异常（不计入统计；谓词判定）
    public func addExclusion(pred: (Exception) -> Bool): CircuitBreaker {
        this.mutex.lock()
        try {
            this.exclusions.add(pred)
            return this
        } finally {
            this.mutex.unlock()
        }
    }

    public func setCanaryRatio(r: Float64): CircuitBreaker {
        this.limiter.setCanaryRatio(r)
        return this
    }

    // 半开探针占用数（测试用）
    public func halfOpenCurrentCalls(): Int64 {
        return this.limiter.currentCalls()
    }

    /*
     * 执行受熔断器保护的调用。
     * - OPEN 冷却期内拒绝（CircuitBreakerError 或走 fallback）
     * - evaluate 返回 false 视为业务失败
     * - 排除异常不计统计但归还半开探针槽
     */
    public func call<T>(f: () -> T, evaluate!: (T) -> Bool = { _ => true },
        fallback!: ?() -> T = None): T {
        let gateResult = this.gate()
        if (!gateResult[0]) {
            match (fallback) {
                case Some(fb) => return fb()
                case None => throw CircuitBreakerError(this.name, this.state())
            }
        }
        let slotHeld = gateResult[1]
        let start = nowMs()
        try {
            let result = f()
            let duration = nowMs() - start
            if (evaluate(result)) {
                this.onSuccess(duration)
            } else {
                this.onFailure(duration)
            }
            return result
        } catch (e: Exception) {
            if (this.isExcluded(e)) {
                // 排除异常：不计统计，但须归还探针槽
                if (slotHeld) {
                    this.limiter.release()
                }
                throw e
            }
            let duration = nowMs() - start
            this.onFailure(duration)
            throw e
        }
    }

    public func reset(): Unit {
        this.mutex.lock()
        try {
            this.currentState = CircuitState.Closed
            this.statsData.totalCalls = 0
            this.statsData.successfulCalls = 0
            this.statsData.failedCalls = 0
            this.statsData.rejectedCalls = 0
            this.statsData.stateChanges = 0
            this.statsData.consecutiveFailures = 0
            this.statsData.consecutiveSuccesses = 0
            this.statsData.canaryAllowed = 0
            this.statsData.canaryRejected = 0
            this.window.reset()
            this.limiter.reset()
            this.halfOpenSuccessCount = 0
        } finally {
            this.mutex.unlock()
        }
    }

    // ---------------- 内部 ----------------

    private func isExcluded(e: Exception): Bool {
        this.mutex.lock()
        try {
            for (pred in this.exclusions) {
                if (pred(e)) {
                    return true
                }
            }
            return false
        } finally {
            this.mutex.unlock()
        }
    }

    // 门控：返回 (是否放行, 是否占用半开探针槽)
    private func gate(): (Bool, Bool) {
        this.mutex.lock()
        try {
            match (this.currentState) {
                case Closed =>
                    return (true, false)
                case Open =>
                    let now = nowMs()
                    if (this.statsData.lastFailureTimeMs >= 0.0 &&
                        now - this.statsData.lastFailureTimeMs < this.config.timeoutMs) {
                        this.statsData.rejectedCalls += 1
                        return (false, false)
                    }
                    // 冷却结束：切入半开并尝试占用探针槽
                    this.transitionToLocked(CircuitState.HalfOpen)
                    if (this.limiter.acquire()) {
                        this.statsData.canaryAllowed += 1
                        return (true, true)
                    }
                    this.statsData.rejectedCalls += 1
                    return (false, false)
                case HalfOpen =>
                    if (this.limiter.acquire()) {
                        this.statsData.canaryAllowed += 1
                        return (true, true)
                    }
                    // 区分「并发满」与「金丝雀配额尽」
                    var canaryWindow = roundHalfEvenF(Float64(this.config.halfOpenMaxCalls) *
                        this.limiter.canaryRatio())
                    if (canaryWindow < 1) {
                        canaryWindow = 1
                    }
                    if (this.limiter.currentCalls() >= canaryWindow) {
                        this.statsData.canaryRejected += 1
                    } else {
                        this.statsData.rejectedCalls += 1
                    }
                    return (false, false)
            }
        } finally {
            this.mutex.unlock()
        }
    }

    private func onSuccess(durationMs: Float64): Unit {
        this.mutex.lock()
        try {
            this.statsData.totalCalls += 1
            this.statsData.successfulCalls += 1
            this.statsData.lastSuccessTimeMs = nowMs()
            this.statsData.consecutiveFailures = 0
            this.statsData.consecutiveSuccesses += 1
            this.window.recordSuccess()
            if (durationMs > this.config.slowCallDurationThresholdMs) {
                this.window.recordSlowCall()
            }
            if (this.currentState == CircuitState.HalfOpen) {
                this.halfOpenSuccessCount += 1
                this.limiter.release()
                if (this.halfOpenSuccessCount >= this.config.successThreshold) {
                    this.transitionToLocked(CircuitState.Closed)
                    this.window.reset()
                }
            }
            // 慢调用率跳闸仅在显式配置该策略时才有意义
            if (this.config.tripStrategy == TripStrategy.SlowCallRate) {
                this.maybeTripOnSlowRateLocked(false)
            }
        } finally {
            this.mutex.unlock()
        }
    }

    private func onFailure(durationMs: Float64): Unit {
        this.mutex.lock()
        try {
            this.statsData.totalCalls += 1
            this.statsData.failedCalls += 1
            this.statsData.lastFailureTimeMs = nowMs()
            this.statsData.consecutiveFailures += 1
            this.statsData.consecutiveSuccesses = 0
            this.window.recordFailure()
            if (durationMs > this.config.slowCallDurationThresholdMs) {
                this.window.recordSlowCall()
            }
            if (this.currentState == CircuitState.HalfOpen) {
                this.limiter.release()
                this.transitionToLocked(CircuitState.Open)
            } else {
                this.maybeTripLocked()
            }
        } finally {
            this.mutex.unlock()
        }
    }

    private func maybeTripLocked(): Unit {
        let strategy = this.config.tripStrategy
        if ((strategy == TripStrategy.ConsecutiveFailures || strategy == TripStrategy.Combined) &&
            this.statsData.consecutiveFailures >= this.config.consecutiveFailureThreshold) {
            this.transitionToLocked(CircuitState.Open)
            return
        }
        if (strategy == TripStrategy.ConsecutiveFailures) {
            return
        }
        if (this.window.totalCalls() < this.config.minimumCalls) {
            return
        }
        // S1：滑动窗口累计失败次数（独立触发条件，与连续/失败率为「或」关系）
        if (strategy == TripStrategy.Combined) {
            if (this.window.failureCount() >= this.config.failureThreshold) {
                this.transitionToLocked(CircuitState.Open)
                return
            }
        }
        if (strategy == TripStrategy.ErrorRate || strategy == TripStrategy.Combined) {
            if (this.window.failureRate() >= this.config.failureRateThreshold) {
                this.transitionToLocked(CircuitState.Open)
                return
            }
        }
        if (strategy == TripStrategy.SlowCallRate) {
            this.maybeTripOnSlowRateLocked(true)
        }
    }

    private func maybeTripOnSlowRateLocked(force: Bool): Unit {
        if (this.window.totalCalls() < this.config.minimumCalls && !force) {
            return
        }
        if (this.window.slowCallRate() >= this.config.slowCallRateThreshold) {
            this.transitionToLocked(CircuitState.Open)
        }
    }

    private func transitionToLocked(newState: CircuitState): Unit {
        if (this.currentState == newState) {
            return
        }
        this.currentState = newState
        this.statsData.stateChanges += 1
        if (newState == CircuitState.HalfOpen) {
            this.limiter.reset()
            this.halfOpenSuccessCount = 0
        }
    }
}
