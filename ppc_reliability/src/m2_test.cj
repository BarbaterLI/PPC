package ppc_reliability

/*
 * M2 新增模块测试：retry / rate_limiter / execution / timeout_calc。
 * 对齐计划 G2 门验收：限速精度、历史往返、故障注入状态机。
 */

import std.collection.ArrayList
import std.unittest.*
import std.unittest.testmacro

func assertThatRel(cond: Bool, msg: String): Unit {
    if (!cond) {
        throw IllegalArgumentException("断言失败: ${msg}")
    }
}

// 闭包不能捕获 var（仓颉限制），用 class 引用容器包装可变状态
class BoxInt {
    public var v: Int64 = 0
}

class BoxStrList {
    public var items = ArrayList<String>()
}

// ============================ retry ============================

@Test
func testRetryExponentialCurve(): Unit {
    var c = RetryConfig()
    c.maxRetries = 3
    c.baseDelay = 1.0
    c.exponentialBase = 2.0
    c.jitter = -1.0 // 关抖动，确定性验证
    assertThatRel(approx(calculateDelay(c, 0), 1.0), "第1次 1s")
    assertThatRel(approx(calculateDelay(c, 1), 2.0), "第2次 2s")
    assertThatRel(approx(calculateDelay(c, 2), 4.0), "第3次 4s")
}

@Test
func testRetryLinearAndFixed(): Unit {
    var lin = RetryConfig()
    lin.curve = BackoffCurve.Linear
    lin.baseDelay = 0.5
    lin.jitter = -1.0
    assertThatRel(approx(calculateDelay(lin, 0), 0.5), "线性第1次")
    assertThatRel(approx(calculateDelay(lin, 3), 2.0), "线性第4次")
    var fx = RetryConfig()
    fx.curve = BackoffCurve.Fixed
    fx.baseDelay = 2.0
    fx.jitter = -1.0
    assertThatRel(approx(calculateDelay(fx, 0), 2.0), "固定第1次")
    assertThatRel(approx(calculateDelay(fx, 5), 2.0), "固定第6次")
}

@Test
func testRetryMaxDelayClamp(): Unit {
    var c = RetryConfig()
    c.baseDelay = 1.0
    c.exponentialBase = 10.0
    c.maxDelay = 5.0
    c.jitter = -1.0
    assertThatRel(approx(calculateDelay(c, 5), 5.0), "上限钳制 5s")
}

@Test
func testRetryAfterPriority(): Unit {
    var c = RetryConfig()
    c.baseDelay = 1.0
    c.maxDelay = 60.0
    c.jitter = -1.0
    c.retryAfterExtractor = Some({ e =>
        match (retryAfterFromMessage(e)) {
            case Some(v) => Some(v)
            case None => None
        }
    })
    let e = IllegalArgumentException("服务端限流 retry_after=7")
    assertThatRel(approx(calculateDelay(c, 0, error: Some(e)), 7.0), "Retry-After 优先")
}

@Test
func testRetryCallSucceedsEventually(): Unit {
    var c = RetryConfig()
    c.maxRetries = 3
    c.baseDelay = 0.01
    c.maxDelay = 0.05
    c.jitter = -1.0
    let calls = BoxInt()
    let result = retryCall("flaky", c, { =>
        calls.v += 1
        if (calls.v < 3) {
            throw IllegalArgumentException("temporary")
        }
        "ok"
    })
    assertThatRel(result == "ok", "最终成功")
    assertThatRel(calls.v == 3, "尝试 3 次: ${calls.v}")
}

@Test
func testRetryCallGivesUp(): Unit {
    var c = RetryConfig()
    c.maxRetries = 2
    c.baseDelay = 0.01
    c.jitter = -1.0
    let calls = BoxInt()
    var caught = false
    try {
        let _: String = retryCall("always-fail", c, { =>
            calls.v += 1
            throw IllegalArgumentException("permanent-ish")
        })
    } catch (_: Exception) {
        caught = true
    }
    assertThatRel(caught, "重试耗尽抛异常")
    assertThatRel(calls.v == 3, "1 + 2 重试: ${calls.v}")
}

@Test
func testRetryNonRetryableNames(): Unit {
    var c = RetryConfig()
    c.maxRetries = 3
    c.baseDelay = 0.01
    var names = ArrayList<String>()
    names.add("Quota")
    c.nonRetryableNames = names
    let calls = BoxInt()
    try {
        let _: String = retryCall("quota", c, { =>
            calls.v += 1
            throw IllegalArgumentException("QuotaError: 配额用尽")
        })
    } catch (_: Exception) {
        ()
    }
    assertThatRel(calls.v == 1, "配额错误不重试: ${calls.v}")
}

// ============================ rate_limiter ============================

@Test
func testTokenBucketBurstThenReject(): Unit {
    let b = TokenBucketRateLimiter(capacity: 3.0, refillRate: 100.0)
    assertThatRel(b.tryAcquire().allowed, "1")
    assertThatRel(b.tryAcquire().allowed, "2")
    assertThatRel(b.tryAcquire().allowed, "3")
    let r = b.tryAcquire()
    assertThatRel(!r.allowed, "桶空拒绝")
    assertThatRel(r.waitTime >= 0.0, "等待时间非负")
}

@Test
func testTokenBucketRefill(): Unit {
    let b = TokenBucketRateLimiter(capacity: 2.0, refillRate: 200.0)
    assertThatRel(b.tryAcquire(n: 2).allowed, "一次取 2")
    assertThatRel(!b.tryAcquire().allowed, "空")
    sleepMsRel(60) // 200/s × 0.06s = 12 令牌（上限 2）
    assertThatRel(b.tryAcquire().allowed, "补充后可取")
}

@Test
func testTokenBucketStats(): Unit {
    let b = TokenBucketRateLimiter(capacity: 5.0, refillRate: 10.0)
    b.tryAcquire()
    b.tryAcquire()
    b.tryAcquire(n: 10) // 超容拒绝
    let (_, _, _, granted, rejected) = b.getStats()
    assertThatRel(granted == 2, "授予 2: ${granted}")
    assertThatRel(rejected == 1, "拒绝 1: ${rejected}")
}

@Test
func testSlidingWindowLimit(): Unit {
    let w = SlidingWindowRateLimiter(maxRequests: 3, windowSize: 0.5)
    assertThatRel(w.tryAcquire().allowed, "1")
    assertThatRel(w.tryAcquire().allowed, "2")
    assertThatRel(w.tryAcquire().allowed, "3")
    assertThatRel(!w.tryAcquire().allowed, "窗口满拒绝")
    sleepMsRel(600)
    assertThatRel(w.tryAcquire().allowed, "滑出窗口后可再取")
    let (maxR, _, _, granted, _) = w.getStats()
    assertThatRel(maxR == 3, "上限 3")
    assertThatRel(granted == 4, "累计授予 4: ${granted}")
}

@Test
func testAdaptiveRateBackoffAndRecovery(): Unit {
    let a = AdaptiveRateLimiter(minRate: 0.1, maxRate: 4.0)
    assertThatRel(approx(a.rate(), 4.0), "初始满速")
    a.reportFailure()
    assertThatRel(approx(a.rate(), 2.0), "失败降半: ${a.rate()}")
    a.reportFailure()
    assertThatRel(approx(a.rate(), 1.0), "再降半: ${a.rate()}")
    a.reportSuccess()
    assertThatRel(a.rate() > 1.0, "成功恢复: ${a.rate()}")
    a.reportFailure()
    a.reportFailure()
    a.reportFailure()
    a.reportFailure()
    assertThatRel(approx(a.rate(), 0.1), "下限钳制: ${a.rate()}")
}

// ============================ execution ============================

@Test
func testClassifyException(): Unit {
    assertThatRel(classifyException(IllegalArgumentException("NetworkException: x")) ==
        ErrorCategory.Network, "网络类")
    assertThatRel(classifyException(IllegalArgumentException("TimeoutException: y")) ==
        ErrorCategory.TimeoutC, "超时类")
    assertThatRel(classifyException(IllegalArgumentException("QuotaError: z")) ==
        ErrorCategory.Quota, "配额类")
    assertThatRel(classifyException(IllegalArgumentException("PermanentError: w")) ==
        ErrorCategory.Permanent, "永久类")
    assertThatRel(classifyException(IllegalArgumentException("随便")) ==
        ErrorCategory.UnknownC, "未知类")
}

@Test
func testRetryPolicyDelayDelegation(): Unit {
    var p = RetryPolicy(createTtsRetryPolicy())
    p.config.jitter = -1.0
    assertThatRel(approx(p.getDelay(0), 0.5), "TTS 第1次 0.5s")
    assertThatRel(approx(p.getDelay(1), 1.0), "TTS 第2次 1s")
    assertThatRel(p.shouldRetry(0, IllegalArgumentException("NetworkException: x")), "网络错误可重试")
    assertThatRel(!p.shouldRetry(5, IllegalArgumentException("x")), "次数上限不重试")
}

@Test
func testExecuteWithCircuitRetryEvents(): Unit {
    var policy = RetryPolicy(createTtsRetryPolicy())
    policy.config.maxRetries = 2
    policy.config.baseDelay = 0.01
    policy.config.maxDelay = 0.02
    policy.config.jitter = -1.0
    let events = BoxStrList()
    policy.onRetryEvent = Some({ e => events.items.add(e.eventType.name()) })
    let calls = BoxInt()
    let cb = CircuitBreaker("test-m2", config: CircuitBreakerConfig())
    let out = executeWithCircuitRetry(cb, policy, "flaky-op", { =>
        calls.v += 1
        if (calls.v < 3) {
            throw IllegalArgumentException("NetworkException: 暂时错误")
        }
        42
    })
    assertThatRel(out == 42, "结果正确")
    assertThatRel(calls.v == 3, "3 次尝试")
    assertThatRel(events.items.size == 2, "2 个 retry 事件: ${events.items.size}")
    assertThatRel(events.items[0] == "retry", "事件类型")
}

@Test
func testExecuteWithCircuitGiveUp(): Unit {
    var policy = RetryPolicy(createTtsRetryPolicy())
    policy.config.maxRetries = 1
    policy.config.baseDelay = 0.01
    policy.config.jitter = -1.0
    let cb = CircuitBreaker("giveup", config: CircuitBreakerConfig())
    var caught = false
    try {
        let _ = executeWithCircuitRetry(cb, policy, "dead", { =>
            throw IllegalArgumentException("TimeoutException: 总超时")
        })
    } catch (_: Exception) {
        caught = true
    }
    assertThatRel(caught, "耗尽后抛出")
    assertThatRel(cb.stats().failedCalls >= 2, "熔断器记录失败: ${cb.stats().failedCalls}")
}

@Test
func testCreateTtsCircuitBreakerPreset(): Unit {
    let cb = createTtsCircuitBreaker()
    assertThatRel(cb.state() == CircuitState.Closed, "初始关闭")
    assertThatRel(cb.config.minimumCalls == 20, "窗口 20")
    assertThatRel(cb.config.halfOpenMaxCalls == 3, "半开 3")
}

// ============================ timeout ============================

@Test
func testTimeoutFixedMode(): Unit {
    let cfg = TimeoutConfig()
    cfg.mode = TimeoutMode.Fixed
    cfg.fixedTimeoutMs = 12345.0
    let calc = TimeoutCalculator(config: cfg)
    let r = calc.calculate("op")
    assertThatRel(approx(r.timeoutMs, 12345.0), "固定值: ${r.timeoutMs}")
    assertThatRel(!r.usedHistory, "未用历史")
}

@Test
func testTimeoutComplexityMode(): Unit {
    let cfg = TimeoutConfig()
    cfg.mode = TimeoutMode.Complexity
    cfg.baseMs = 1000.0
    cfg.perUnitMs = 200.0
    cfg.minTimeoutMs = 100.0
    cfg.maxTimeoutMs = 100000.0
    let calc = TimeoutCalculator(config: cfg)
    assertThatRel(approx(calc.calculate("op", units: 10).timeoutMs, 3000.0), "1000+200×10")
}

@Test
func testTimeoutHybridColdStartFallback(): Unit {
    // 无历史 → 回退 complexity（fallback 原则）
    let cfg = TimeoutConfig()
    cfg.mode = TimeoutMode.Hybrid
    cfg.baseMs = 2000.0
    cfg.perUnitMs = 100.0
    cfg.minTimeoutMs = 100.0
    cfg.maxTimeoutMs = 100000.0
    let calc = TimeoutCalculator(config: cfg)
    let r = calc.calculate("cold-op", units: 5)
    assertThatRel(!r.usedHistory, "冷启动标记")
    assertThatRel(approx(r.timeoutMs, 2500.0), "回退 complexity: ${r.timeoutMs}")
}

@Test
func testTimeoutHistoryWarm(): Unit {
    let cfg = TimeoutConfig()
    cfg.mode = TimeoutMode.History
    cfg.minTimeoutMs = 100.0
    cfg.maxTimeoutMs = 100000.0
    cfg.percentileMultiplier = 1.0
    let hist = TimeoutHistory()
    // 10 个样本 100ms..1000ms → P95 ≈ 955
    for (i in 0..10) {
        hist.add(RequestRecord("warm", 100.0 * Float64(i + 1), true, 0))
    }
    let calc = TimeoutCalculator(config: cfg, history: hist)
    let r = calc.calculate("warm")
    assertThatRel(r.usedHistory, "使用历史")
    assertThatRel(r.timeoutMs > 900.0 && r.timeoutMs < 1000.0, "P95 区间: ${r.timeoutMs}")
}

@Test
func testTimeoutHistoryPersistRoundTrip(): Unit {
    let hist = TimeoutHistory()
    hist.add(RequestRecord("opA", 123.0, true, 111))
    hist.add(RequestRecord("opB", 456.5, false, 222))
    hist.recordTimeout()
    hist.recordTimeout()
    hist.recordTimeout()
    let path = "/tmp/ppc-cj-timeout-hist-test.json"
    hist.save(path)
    let hist2 = TimeoutHistory()
    hist2.load(path)
    assertThatRel(hist2.size() == 2, "记录数往返: ${hist2.size()}")
    let ds = hist2.durationsFor("opA")
    assertThatRel(ds.size == 1 && approx(ds[0], 123.0), "opA 时长往返")
    assertThatRel(hist2.recentTimeoutCount() == 3, "超时计数往返: ${hist2.recentTimeoutCount()}")
    // 统计
    let st = hist2.stats()
    assertThatRel(st.count == 2, "统计数")
    assertThatRel(approx(st.minMs, 123.0), "最小值")
    assertThatRel(approx(st.maxMs, 456.5), "最大值")
}

@Test
func testTimeoutClamp(): Unit {
    let cfg = TimeoutConfig()
    cfg.mode = TimeoutMode.Complexity
    cfg.baseMs = 10.0
    cfg.perUnitMs = 1.0
    cfg.minTimeoutMs = 5000.0
    let calc = TimeoutCalculator(config: cfg)
    assertThatRel(approx(calc.calculate("x", units: 1).timeoutMs, 5000.0), "下限钳制")
    cfg.maxTimeoutMs = 6000.0
    assertThatRel(approx(calc.calculate("x", units: 99999).timeoutMs, 6000.0), "上限钳制")
}

func approx(a: Float64, b: Float64): Bool {
    let d = a - b
    if (d < 0.0) {
        -d < 0.01
    } else {
        d < 0.01
    }
}
