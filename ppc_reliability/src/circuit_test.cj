package ppc_reliability

import std.sync.Mutex
import std.unittest.*
import std.unittest.testmacro

/*
 * P0-6 回归：并发工作池 + 熔断器行为。
 * 移植源参数化用例（tests/unit/reliability/test_circuit.py）+
 * 64 并发压测（开合恢复时序断言）。
 */

class BoomException <: Exception {
    init() { super("boom") }
}

class ExcludedException <: Exception {
    init() { super("excluded") }
}

// 与源 _make_cb 等价的构造器
func makeCb(failureThreshold!: Int64 = 3, successThreshold!: Int64 = 2, timeoutMs!: Float64 = 100.0,
    minimumCalls!: Int64 = 3, failureRateThreshold!: Float64 = 0.5,
    tripStrategy!: TripStrategy = TripStrategy.Combined,
    consecutiveFailureThreshold!: Int64 = 5, halfOpenMaxCalls!: Int64 = 3,
    halfOpenCanaryRatio!: Float64 = 0.05,
    slowCallRateThreshold!: Float64 = 0.8,
    slowCallDurationThresholdMs!: Float64 = 30000.0): CircuitBreaker {
    let cfg = CircuitBreakerConfig()
    cfg.failureThreshold = failureThreshold
    cfg.successThreshold = successThreshold
    cfg.timeoutMs = timeoutMs
    cfg.minimumCalls = minimumCalls
    cfg.failureRateThreshold = failureRateThreshold
    cfg.tripStrategy = tripStrategy
    cfg.consecutiveFailureThreshold = consecutiveFailureThreshold
    cfg.halfOpenMaxCalls = halfOpenMaxCalls
    cfg.halfOpenCanaryRatio = halfOpenCanaryRatio
    cfg.slowCallRateThreshold = slowCallRateThreshold
    cfg.slowCallDurationThresholdMs = slowCallDurationThresholdMs
    return CircuitBreaker("test", config: cfg)
}

func boom(): Unit {
    throw BoomException()
}

@Test
func testInitialStateIsClosed(): Unit {
    let cb = makeCb()
    @Assert(cb.state(), CircuitState.Closed)
}

@Test
func testConsecutiveFailureStrategyTrips(): Unit {
    let cb = makeCb(tripStrategy: TripStrategy.ConsecutiveFailures, consecutiveFailureThreshold: 2,
        minimumCalls: 100)
    var threw1 = false
    try {
        cb.call({ => boom() })
    } catch (e: BoomException) {
        threw1 = true
    }
    @Assert(threw1, true)
    var threw2 = false
    try {
        cb.call({ => boom() })
    } catch (e: BoomException) {
        threw2 = true
    }
    @Assert(threw2, true)
    // 2 次连续失败后开闸
    @Assert(cb.state(), CircuitState.Open)
    var threw3 = false
    try {
        cb.call({ => boom() })
    } catch (e: CircuitBreakerError) {
        threw3 = true
    }
    @Assert(threw3, true)
}

@Test
func testErrorRateStrategyTrips(): Unit {
    let cb = makeCb(tripStrategy: TripStrategy.ErrorRate, minimumCalls: 3,
        failureRateThreshold: 0.5, consecutiveFailureThreshold: 100)
    var f1 = false
    try {
        cb.call({ => boom() })
    } catch (e: BoomException) { f1 = true }
    @Assert(f1, true)
    var f2 = false
    try {
        cb.call({ => boom() })
    } catch (e: BoomException) { f2 = true }
    @Assert(f2, true)
    let ok = cb.call({ => "ok" })
    @Assert(ok, "ok")
    // 2/3 = 0.667 ≥ 0.5 → 开闸
    var f3 = false
    try {
        cb.call({ => boom() })
    } catch (e: BoomException) { f3 = true }
    @Assert(f3, true)
    @Assert(cb.state(), CircuitState.Open)
}

@Test
func testCumulativeFailuresTripWhenRateLow(): Unit {
    // S1：failure_threshold 作为独立触发条件（非连续、失败率低）
    let cb = makeCb(failureThreshold: 3, minimumCalls: 5, failureRateThreshold: 0.9,
        consecutiveFailureThreshold: 10, tripStrategy: TripStrategy.Combined)
    let calls: Array<Bool> = [true, false, true, false, true] // true=boom
    for (i in 0..calls.size) {
        if (calls[i]) {
            var threw = false
            try {
                cb.call({ => boom() })
            } catch (e: BoomException) { threw = true }
            @Assert(threw, true)
        } else {
            cb.call({ => "ok" })
        }
        if (i < calls.size - 1) {
            @Assert(cb.state(), CircuitState.Closed)
        }
    }
    @Assert(cb.state(), CircuitState.Open)
    @Assert(cb.stats().failedCalls, 3)
}

@Test
func testCumulativeFailureBelowThresholdKeepsClosed(): Unit {
    let cb = makeCb(failureThreshold: 3, minimumCalls: 5, failureRateThreshold: 0.9,
        consecutiveFailureThreshold: 10, tripStrategy: TripStrategy.Combined)
    let calls: Array<Bool> = [true, false, true, false, false]
    for (c in calls) {
        if (c) {
            try {
                cb.call({ => boom() })
            } catch (e: BoomException) { () }
        } else {
            cb.call({ => "ok" })
        }
    }
    @Assert(cb.state(), CircuitState.Closed)
}

func boomStr(): String {
    throw BoomException()
}

@Test
func testFallbackUsedWhenOpen(): Unit {
    let cb = makeCb(tripStrategy: TripStrategy.ConsecutiveFailures, consecutiveFailureThreshold: 2)
    try { cb.call({ => boomStr() }) } catch (e: BoomException) { () }
    try { cb.call({ => boomStr() }) } catch (e: BoomException) { () }
    // 开闸后走回退
    let result = cb.call({ => boomStr() }, fallback: Some({ => "fallback" }))
    @Assert(result, "fallback")
    // 不给回退则抛 CircuitBreakerError
    var threw = false
    try {
        cb.call({ => "never" })
    } catch (e: CircuitBreakerError) { threw = true }
    @Assert(threw, true)
}

@Test
func testExcludedExceptionsDoNotCount(): Unit {
    let cb = makeCb(tripStrategy: TripStrategy.ConsecutiveFailures, consecutiveFailureThreshold: 3)
    cb.addExclusion({ e => e is ExcludedException })
    for (_ in 0..10) {
        var threw = false
        try {
            cb.call({ => throw ExcludedException() })
        } catch (e: ExcludedException) { threw = true }
        @Assert(threw, true)
    }
    // 排除异常不计入 → 仍闭合
    @Assert(cb.state(), CircuitState.Closed)
    @Assert(cb.stats().totalCalls, 0)
}

@Test
func testEvaluateBusinessFailure(): Unit {
    // evaluate=false 计为业务失败
    let cb = makeCb(tripStrategy: TripStrategy.ConsecutiveFailures, consecutiveFailureThreshold: 2)
    let bad = cb.call({ => "corrupt-audio" }, evaluate: { v => v == "ok" })
    @Assert(bad, "corrupt-audio")
    cb.call({ => "corrupt-audio" }, evaluate: { v => v == "ok" })
    @Assert(cb.state(), CircuitState.Open)
    @Assert(cb.stats().failedCalls, 2)
}

@Test
func testHalfOpenCanaryRejectsExtraCalls(): Unit {
    let cb = makeCb(tripStrategy: TripStrategy.ConsecutiveFailures, consecutiveFailureThreshold: 1,
        timeoutMs: 0.0, halfOpenMaxCalls: 2, halfOpenCanaryRatio: 0.5)
    // 熔断 → OPEN
    var t1 = false
    try { cb.call({ => boom() }) } catch (e: BoomException) { t1 = true }
    @Assert(t1, true)
    @Assert(cb.state(), CircuitState.Open)
    @Assert(cb.stats().totalCalls, 1)
    // timeout=0 → 下一调用切入半开；首个探针放行（1/1 金丝雀槽），但函数仍抛错 → 回 OPEN
    var t2 = false
    try { cb.call({ => boom() }) } catch (e: BoomException) { t2 = true }
    @Assert(t2, true)
    @Assert(cb.state(), CircuitState.Open)
    @Assert(cb.stats().totalCalls, 2)
    @Assert(cb.stats().stateChanges >= 1, true)
}

@Test
func testExcludedExceptionReleasesProbeSlot(): Unit {
    // 半开探针抛出排除异常：槽位必须归还、状态不被排除异常改动
    let cb = makeCb(tripStrategy: TripStrategy.ConsecutiveFailures, consecutiveFailureThreshold: 1,
        timeoutMs: 0.0, halfOpenMaxCalls: 1, halfOpenCanaryRatio: 1.0)
    cb.addExclusion({ e => e is ExcludedException })
    try { cb.call({ => boom() }) } catch (e: BoomException) { () }
    @Assert(cb.state(), CircuitState.Open)
    var threw = false
    try {
        cb.call({ => throw ExcludedException() })
    } catch (e: ExcludedException) { threw = true }
    @Assert(threw, true)
    @Assert(cb.halfOpenCurrentCalls(), 0) // 槽位已归还
    @Assert(cb.state(), CircuitState.HalfOpen)
}

@Test
func testResetClearsState(): Unit {
    let cb = makeCb(tripStrategy: TripStrategy.ConsecutiveFailures, consecutiveFailureThreshold: 1)
    try { cb.call({ => boom() }) } catch (e: BoomException) { () }
    @Assert(cb.state(), CircuitState.Open)
    cb.reset()
    @Assert(cb.state(), CircuitState.Closed)
    @Assert(cb.stats().totalCalls, 0)
}

// ---------------- 慢调用率策略 ----------------

@Test
func testSlowCallRateTrips(): Unit {
    let cb = makeCb(tripStrategy: TripStrategy.SlowCallRate, minimumCalls: 3,
        slowCallRateThreshold: 0.5, slowCallDurationThresholdMs: 30.0)
    // 2 次慢调用 + 1 次快调用 → 2/3 慢 → 开闸
    cb.call({ => sleepMsRel(80); "slow" })
    cb.call({ => sleepMsRel(80); "slow" })
    cb.call({ => "fast" })
    @Assert(cb.state(), CircuitState.Open)
}

func sleepMsRel(ms: Int64): Unit {
    sleep(Duration.millisecond * ms)
}

// ---------------- 64 并发压测：开合恢复时序 ----------------

class StressStats {
    let mutex = Mutex()
    var executed = 0
    var failed = 0
    var rejected = 0

    func incExecuted(): Unit {
        this.mutex.lock()
        try {
            this.executed += 1
        } finally {
            this.mutex.unlock()
        }
    }

    func incFailed(): Unit {
        this.mutex.lock()
        try {
            this.failed += 1
        } finally {
            this.mutex.unlock()
        }
    }

    func incRejected(): Unit {
        this.mutex.lock()
        try {
            this.rejected += 1
        } finally {
            this.mutex.unlock()
        }
    }
}


// 压测辅助：失败任务（经熔断器，统计执行/失败/拒绝）
func runFailingTask(cb: CircuitBreaker, st: StressStats): Unit {
    try {
        cb.call({ => failOnce(st) })
    } catch (e: BoomException) {
        st.incFailed()
    } catch (e: CircuitBreakerError) {
        st.incRejected()
    }
}

func failOnce(st: StressStats): Unit {
    st.incExecuted()
    throw BoomException()
}

// 压测辅助：成功任务（经熔断器）
func runSucceedingTask(cb: CircuitBreaker, st: StressStats): Unit {
    try {
        cb.call({ => succeedOnce(st) })
    } catch (e: CircuitBreakerError) {
        st.incRejected()
    }
}

func succeedOnce(st: StressStats): String {
    st.incExecuted()
    return "ok"
}

@Test
func testConcurrent64Stress(): Unit {
    // 64 个并发任务全部失败 → 熔断开启；随后冷却结束探活恢复闭合。
    let cb = makeCb(tripStrategy: TripStrategy.ConsecutiveFailures,
        consecutiveFailureThreshold: 5, timeoutMs: 300.0,
        successThreshold: 3, halfOpenMaxCalls: 4, halfOpenCanaryRatio: 1.0)
    let st = StressStats()
    let pool = WorkerPool(16)
    for (_ in 0..64) {
        pool.submit({ => runFailingTask(cb, st) })
    }
    pool.waitAll()
    // 第一波：熔断开启，后续调用被拒
    @Assert(cb.state(), CircuitState.Open)
    @Assert(st.rejected >= 1, true) // 64 并发下必然有被拒的
    @Assert(st.executed + st.rejected, 64)
    @Assert(st.failed >= 5, true) // 至少连续 5 次失败才开闸
    @Assert(cb.stats().failedCalls >= 5, true)
    @Assert(cb.stats().canaryAllowed, 0) // 波内从未进入半开
    let st1 = cb.stats()
    @Assert(st1.totalCalls + st1.rejectedCalls, 64)
    // 冷却 400ms > 300ms
    sleepMsRel(400)
    // 探活：3 次成功 → 半开 → 闭合
    let r1 = cb.call({ => "probe-1" })
    @Assert(r1, "probe-1")
    @Assert(cb.state(), CircuitState.HalfOpen)
    let r2 = cb.call({ => "probe-2" })
    @Assert(r2, "probe-2")
    let r3 = cb.call({ => "probe-3" })
    @Assert(r3, "probe-3")
    @Assert(cb.state(), CircuitState.Closed)
    @Assert(cb.stats().stateChanges >= 2, true) // Closed→Open→HalfOpen→Closed
    // 闭合后恢复正常放行
    let r4 = cb.call({ => "after-recovery" })
    @Assert(r4, "after-recovery")
    @Assert(cb.state(), CircuitState.Closed)
    pool.close()
}

@Test
func testConcurrent64MixedWithRecovery(): Unit {
    // 混合波次：失败波开闸 → 冷却 → 成功波经半开恢复 → 后续全放行
    let cb = makeCb(tripStrategy: TripStrategy.ConsecutiveFailures,
        consecutiveFailureThreshold: 4, timeoutMs: 250.0,
        successThreshold: 2, halfOpenMaxCalls: 8, halfOpenCanaryRatio: 1.0)
    let pool = WorkerPool(8)
    let st = StressStats()
    // 失败波
    for (_ in 0..64) {
        pool.submit({ => runFailingTask(cb, st) })
    }
    pool.waitAll()
    @Assert(cb.state(), CircuitState.Open)
    sleepMsRel(350)
    // 成功波：前两个探针成功即闭合；后续任务全部正常执行
    for (_ in 0..64) {
        pool.submit({ => runSucceedingTask(cb, st) })
    }
    pool.waitAll()
    @Assert(cb.state(), CircuitState.Closed)
    // 成功波里被拒的只可能是冷却未结束瞬间抢跑的极少数（350ms > 250ms，通常为 0）
    let stFinal = cb.stats()
    @Assert(stFinal.successfulCalls >= 2, true)
    @Assert(stFinal.consecutiveFailures, 0)
    pool.close()
}
