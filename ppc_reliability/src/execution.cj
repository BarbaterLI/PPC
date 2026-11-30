package ppc_reliability

/*
 * 组合执行器（M2 / T2.4）。
 *
 * 对齐 Python: src/reliability/execution.py。
 *  - RetryPolicy：RetryConfig 的执行器视图（getDelay/shouldRetry 委托 retry.cj）
 *  - classifyException：异常 → 类别（network/timeout/quota/permanent/unknown）
 *  - TaskResult / BatchResult：任务与批次结果
 *  - RetryEventType / RetryEvent：重试事件（供事件总线上报）
 *  - executeWithCircuitRetry：熔断 + 重试组合执行（对齐 create_tts_circuit_breaker 组合语义）
 */

import std.collection.ArrayList

// ============================ 异常分类（对齐 classify_exception） ============================

public enum ErrorCategory {
    | Network
    | TimeoutC
    | Quota
    | Permanent
    | UnknownC

    public func name(): String {
        match (this) {
            case Network => "network"
            case TimeoutC => "timeout"
            case Quota => "quota"
            case Permanent => "permanent"
            case UnknownC => "unknown"
        }
    }
}

extend ErrorCategory <: Equatable<ErrorCategory> {
    public operator func ==(that: ErrorCategory): Bool {
        this.name() == that.name()
    }
}

public func classifyException(e: Exception): ErrorCategory {
    // 匹配完整串（类名 + 消息），与 nameMatches 口径一致
    let full = "${e}"
    if (full.contains("Quota")) {
        return ErrorCategory.Quota
    }
    if (full.contains("Permanent")) {
        return ErrorCategory.Permanent
    }
    if (full.contains("Timeout")) {
        return ErrorCategory.TimeoutC
    }
    if (full.contains("Network") || full.contains("Connection") || full.contains("Socket")) {
        return ErrorCategory.Network
    }
    ErrorCategory.UnknownC
}

// ============================ 结果结构 ============================

public struct TaskResult {
    public let taskId: String
    public let success: Bool
    public let outputPath: Option<String>
    public let duration: Float64
    public let outputSize: Int64
    public let attempts: Int64
    public let error: Option<String>

    public init(taskId: String, success: Bool, outputPath!: Option<String> = None,
        duration!: Float64 = 0.0, outputSize!: Int64 = 0, attempts!: Int64 = 1,
        error!: Option<String> = None) {
        this.taskId = taskId
        this.success = success
        this.outputPath = outputPath
        this.duration = duration
        this.outputSize = outputSize
        this.attempts = attempts
        this.error = error
    }
}

public struct BatchResult {
    public var total: Int64 = 0
    public var succeeded: Int64 = 0
    public var failed: Int64 = 0
    public var duration: Float64 = 0.0
    public var results: ArrayList<TaskResult> = ArrayList<TaskResult>()

    public init() {}

    public mut func add(r: TaskResult): Unit {
        total += 1
        if (r.success) {
            succeeded += 1
        } else {
            failed += 1
        }
        results.add(r)
    }
}

// ============================ 重试事件 ============================

public enum RetryEventType {
    | Retry
    | GiveUp
    | CircuitBreakerTriggered
    | Recovery

    public func name(): String {
        match (this) {
            case Retry => "retry"
            case GiveUp => "give_up"
            case CircuitBreakerTriggered => "circuit_breaker"
            case Recovery => "recovery"
        }
    }
}

public struct RetryEvent {
    public let eventType: RetryEventType
    public let attempt: Int64
    public let maxRetries: Int64
    public let error: Option<String>
    public let delay: Float64

    public init(eventType: RetryEventType, attempt!: Int64 = 0, maxRetries!: Int64 = 3,
        error!: Option<String> = None, delay!: Float64 = 0.0) {
        this.eventType = eventType
        this.attempt = attempt
        this.maxRetries = maxRetries
        this.error = error
        this.delay = delay
    }
}

// ============================ 重试策略视图 ============================

/*
 * 执行器用重试策略（对齐 RetryPolicy：委托单一延迟实现）。
 * 携带事件回调（onRetryEvent），供 CLI/UI 上报。
 */
public struct RetryPolicy {
    public var config: RetryConfig = RetryConfig()
    public var onRetryEvent: Option<(RetryEvent) -> Unit> = None

    public init() {}

    public init(config: RetryConfig) {
        this.config = config
    }

    public func getDelay(attempt: Int64): Float64 {
        calculateDelay(config, attempt)
    }

    public func shouldRetry(attempt: Int64, e: Exception): Bool {
        if (attempt >= config.maxRetries) {
            return false
        }
        shouldRetryOn(config, e)
    }

    public func toDict(): (Int64, Float64, Float64, Float64, Float64) {
        (config.maxRetries, config.baseDelay, config.maxDelay, config.exponentialBase, config.jitter)
    }
}

// ============================ 组合执行器 ============================

/*
 * 熔断 + 重试组合执行（对齐 execution.py 的组合语义）：
 *   1. 熔断器拒绝（CircuitBreakerError）→ 直接上报事件后重抛（不重试）
 *   2. 每次尝试经熔断器记录成败
 *   3. 业务失败按策略重试；半开探测配额由熔断器管理
 * 事件流：Retry / GiveUp / CircuitBreakerTriggered。
 */
public func executeWithCircuitRetry<T>(cb: CircuitBreaker, policy: RetryPolicy,
    operation: String, f: () -> T): T {
    var attempt = 0
    while (true) {
        try {
            return cb.call(f)
        } catch (cbe: CircuitBreakerError) {
            emitEvent(policy, RetryEvent(RetryEventType.CircuitBreakerTriggered,
                attempt: attempt, maxRetries: policy.config.maxRetries))
            throw cbe
        } catch (e: Exception) {
            if (attempt >= policy.config.maxRetries || !policy.shouldRetry(attempt, e)) {
                emitEvent(policy, RetryEvent(RetryEventType.GiveUp,
                    attempt: attempt, maxRetries: policy.config.maxRetries,
                    error: Some("${e}")))
                throw e
            }
            let delay = policy.getDelay(attempt)
            emitEvent(policy, RetryEvent(RetryEventType.Retry,
                attempt: attempt + 1, maxRetries: policy.config.maxRetries,
                error: Some("${e}"), delay: delay))
            sleepMsRel(delay)
            attempt += 1
        }
    }
    throw IllegalStateException("executeWithCircuitRetry: unreachable")
}

func emitEvent(policy: RetryPolicy, e: RetryEvent): Unit {
    match (policy.onRetryEvent) {
        case Some(cb) => cb(e)
        case None => ()
    }
}

// ============================ 工厂（对齐 create_* 系列预设） ============================

public func createNetworkRetryPolicyView(): RetryPolicy {
    RetryPolicy(createNetworkRetryPolicy())
}

public func createTtsRetryPolicyView(): RetryPolicy {
    RetryPolicy(createTtsRetryPolicy())
}

/*
 * TTS 熔断器预设（对齐 create_tts_circuit_breaker）：
 * 失败率策略、窗口 20 次、阈值 50%、半开 3 探测、5s 冷却。
 */
public func createTtsCircuitBreaker(): CircuitBreaker {
    let cfg = CircuitBreakerConfig()
    cfg.tripStrategy = TripStrategy.ErrorRate
    cfg.failureRateThreshold = 0.5
    cfg.minimumCalls = 20
    cfg.halfOpenMaxCalls = 3
    cfg.timeoutMs = 5000.0
    CircuitBreaker("tts-engine", config: cfg)
}
