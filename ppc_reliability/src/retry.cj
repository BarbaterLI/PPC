package ppc_reliability

/*
 * 重试引擎（M2 / T2.1）。
 *
 * 对齐 Python: src/reliability/retry.py。
 *  - BackoffCurve：exponential / linear / fixed
 *  - RetryConfig：次数/基础延迟/上限/指数底/jitter/异常白名单/总预算 deadline
 *  - calculateDelay：曲线计算 + jitter 抖动 + maxDelay 钳制 + Retry-After 优先
 *  - shouldRetry：非重试名单（含 Quota/Permanent 类）优先于白名单
 *  - retryCall<T>：同步重试包装（闭包），带 before/after 回调
 * 仓颉侧异常判定用异常名前缀名单（无运行时类型判定 API），
 * 白名单为空 = 全部可重试（对齐 Python 默认 (Exception,)）。
 */

import std.collection.ArrayList
import std.random.Random
import std.sync.ReentrantMutex
import std.time.DateTime
import std.convert.Parsable

public enum BackoffCurve {
    | Exponential
    | Linear
    | Fixed

    public func name(): String {
        match (this) {
            case Exponential => "exponential"
            case Linear => "linear"
            case Fixed => "fixed"
        }
    }
}

public struct RetryContext {
    public let operation: String
    public let maxRetries: Int64
    public let currentAttempt: Int64
    public let delay: Float64
    public let errors: ArrayList<String>

    init(operation: String, maxRetries: Int64, currentAttempt: Int64, delay: Float64) {
        this.operation = operation
        this.maxRetries = maxRetries
        this.currentAttempt = currentAttempt
        this.delay = delay
        this.errors = ArrayList<String>()
    }

    public func hasMoreRetries(): Bool {
        currentAttempt < maxRetries
    }

    public func addError(e: Exception): Unit {
        errors.add("${e}")
    }
}

/*
 * 重试配置（对齐 Python RetryConfig 字段语义）。
 *  - jitter: 抖动比例（0.0~1.0），<0 表示关闭
 *  - deadline: 总预算秒数，<0 表示无预算
 *  - retryAfterExtractor: 从异常提取 Retry-After 秒数（对齐 retry_after_extractor）
 */
public struct RetryConfig {
    public var maxRetries: Int64 = 3
    public var baseDelay: Float64 = 1.0
    public var maxDelay: Float64 = 60.0
    public var exponentialBase: Float64 = 2.0
    public var jitter: Float64 = 0.1
    public var retryableNames: ArrayList<String> = ArrayList<String>()   // 空 = 全部可重试
    public var nonRetryableNames: ArrayList<String> = ArrayList<String>()
    public var curve: BackoffCurve = BackoffCurve.Exponential
    public var deadline: Float64 = -1.0
    public var retryAfterExtractor: Option<(Exception) -> Option<Float64>> = None
    public var beforeRetry: Option<(RetryContext) -> Unit> = None
    public var afterRetry: Option<(RetryContext, Exception) -> Unit> = None

    public init() {}
}

// 异常短名（去包前缀）：用于名单匹配
func shortErrorName(e: Exception): String {
    let s = "${e}"
    // 形如 "ppc_core.NetworkException: msg" → "NetworkException"
    match (s.indexOf(":")) {
        case Some(i) =>
            let head = s[0..i]
            match (head.lastIndexOf(".")) {
                case Some(d) => head[(d + 1)..head.size]
                case None => head
            }
        case None => s
    }
}

func nameMatches(names: ArrayList<String>, e: Exception): Bool {
    // 匹配完整串（类名 + 消息），消息中的类型线索同样参与判定
    let full = "${e}"
    for (n in names) {
        if (n.size > 0 && full.contains(n)) {
            return true
        }
    }
    false
}

// 是否应重试（对齐 _should_retry：次数外由调用方判断）
public func shouldRetryOn(config: RetryConfig, e: Exception): Bool {
    if (config.nonRetryableNames.size > 0 && nameMatches(config.nonRetryableNames, e)) {
        return false
    }
    // 配额/永久错误永不重试（对齐 QuotaError/PermanentError）
    let full = "${e}"
    if (full.contains("Quota") || full.contains("Permanent")) {
        return false
    }
    if (config.retryableNames.size == 0) {
        return true
    }
    nameMatches(config.retryableNames, e)
}

/*
 * 计算第 attempt+1 次重试前的延迟（attempt 从 0 起，对齐 _calculate_delay）。
 * 顺序：Retry-After 提示优先 → 曲线（exp/linear/fixed）→ jitter 抖动 → maxDelay 钳制。
 */
public func calculateDelay(config: RetryConfig, attempt: Int64, error!: Option<Exception> = None): Float64 {
    // 1. Retry-After 优先
    match (config.retryAfterExtractor) {
        case Some(extract) =>
            match (error) {
                case Some(e) =>
                    match (extract(e)) {
                        case Some(ra) => return clampDelay(config, ra)
                        case None => ()
                    }
                case None => ()
            }
        case None => ()
    }
    // 2. 曲线
    var delay = match (config.curve) {
        case BackoffCurve.Exponential =>
            config.baseDelay * powF(config.exponentialBase, Float64(attempt))
        case BackoffCurve.Linear =>
            config.baseDelay * Float64(attempt + 1)
        case BackoffCurve.Fixed =>
            config.baseDelay
    }
    // 3. jitter（比例抖动，[0, jitter] 上均匀）
    if (config.jitter > 0.0) {
        let r = randF()
        delay = delay * (1.0 + r * config.jitter)
    }
    clampDelay(config, delay)
}

func clampDelay(config: RetryConfig, d: Float64): Float64 {
    if (d > config.maxDelay) {
        config.maxDelay
    } else if (d < 0.0) {
        0.0
    } else {
        d
    }
}

// Float64 幂（整数指数）
func powF(base: Float64, exp: Float64): Float64 {
    // 2^k 用位移；通用用 exp*log 近似（本场景指数为小整数）
    let k = Int64(exp)
    if (Float64(k) == exp) {
        var result = 1.0
        var b = base
        var n = k
        if (n < 0) {
            b = 1.0 / base
            n = -n
        }
        while (n > 0) {
            if (n % 2 == 1) {
                result *= b
            }
            b *= b
            n /= 2
        }
        return result
    }
    // 非整数指数：泰勒近似 e^(exp*ln base)（延迟计算场景足够）
    expLog(base, exp)
}

func expLog(base: Float64, exp: Float64): Float64 {
    if (base <= 0.0) {
        return 0.0
    }
    // ln(base) = n*ln2 + ln(m)，m ∈ [1,2)
    var n = 0
    var m = base
    while (m >= 2.0) {
        m /= 2.0
        n += 1
    }
    while (m < 1.0) {
        m *= 2.0
        n -= 1
    }
    let ln2 = 0.6931471805599453
    let lnM = lnApprox(m)
    let lnBase = Float64(n) * ln2 + lnM
    expApprox(exp * lnBase)
}

func lnApprox(x: Float64): Float64 {
    // x ∈ [1,2)：级数 y=(x-1)/(x+1), ln x = 2(y + y^3/3 + y^5/5 + ...)
    let y = (x - 1.0) / (x + 1.0)
    var sum = 0.0
    var yPow = y
    var k = 1
    while (k <= 21) {
        sum += yPow / Float64(k)
        yPow *= y * y
        k += 2
    }
    2.0 * sum
}

func expApprox(x: Float64): Float64 {
    // e^x = 1 + x + x^2/2! + ...（x 归一化到 [0,1]）
    var n = 0
    var v = x
    while (v > 1.0) {
        v /= 2.0
        n += 1
    }
    while (v < -1.0) {
        v *= 2.0
        n -= 1
    }
    var sum = 1.0
    var term = 1.0
    var i = 1
    while (i <= 24) {
        term *= v / Float64(i)
        sum += term
        i += 1
    }
    var r = sum
    while (n > 0) {
        r *= r
        n -= 1
    }
    r
}

let RETRY_RNG_MTX = ReentrantMutex()
let RETRY_RNG = Random(UInt64(DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()))

func randF(): Float64 {
    synchronized(RETRY_RNG_MTX) {
        Float64(RETRY_RNG.nextUInt64(1000000u64)) / 1000000.0
    }
}

/*
 * 同步重试包装（对齐 retry()）。
 * f 抛异常时按配置重试；重试耗尽 / 不可重试 / 超预算时抛最后异常。
 */
public func retryCall<T>(operation: String, config: RetryConfig, f: () -> T): T {
    let startMs = nowMs()
    var lastError: Option<Exception> = None
    var attempt = 0
    while (attempt <= config.maxRetries) {
        try {
            return f()
        } catch (e: Exception) {
            lastError = Some(e)
            if (attempt == config.maxRetries || !shouldRetryOn(config, e)) {
                throw e
            }
            let delay = calculateDelay(config, attempt, error: Some(e))
            // deadline 检查（对齐 _is_deadline_exceeded）
            if (config.deadline > 0.0) {
                let elapsed = elapsedSinceSec(startMs)
                if (elapsed + delay > config.deadline) {
                    throw e
                }
            }
            let ctx = RetryContext(operation, config.maxRetries, attempt + 1, delay)
            ctx.addError(e)
            match (config.beforeRetry) {
                case Some(cb) => cb(ctx)
                case None => ()
            }
            sleepMsRel(delay)
            match (config.afterRetry) {
                case Some(cb) => cb(ctx, e)
                case None => ()
            }
            attempt += 1
        }
    }
    match (lastError) {
        case Some(e) => throw e
        case None => throw IllegalStateException("retryCall: unreachable")
    }
}

func elapsedSinceSec(startMs: Float64): Float64 {
    (nowMs() - startMs) / 1000.0
}

func sleepMsRel(ms: Float64): Unit {
    if (ms <= 0.0) {
        return
    }
    sleep(Duration.millisecond * Int64(ms * 1000.0) / 1000)
}

// ============================ 预设策略（对齐工厂函数） ============================

// 网络重试：3 次、指数 1s 起、抖动 0.3、网络类异常白名单
public func createNetworkRetryPolicy(): RetryConfig {
    var c = RetryConfig()
    c.maxRetries = 3
    c.baseDelay = 1.0
    c.maxDelay = 30.0
    c.exponentialBase = 2.0
    c.jitter = 0.3
    c.curve = BackoffCurve.Exponential
    let names = ArrayList<String>()
    names.add("Network")
    names.add("Timeout")
    names.add("Connection")
    c.retryableNames = names
    c
}

// TTS 重试：5 次、500ms 起、上限 16s、抖动 0.1
public func createTtsRetryPolicy(): RetryConfig {
    var c = RetryConfig()
    c.maxRetries = 5
    c.baseDelay = 0.5
    c.maxDelay = 16.0
    c.exponentialBase = 2.0
    c.jitter = 0.1
    c.curve = BackoffCurve.Exponential
    c
}

// Retry-After 提取器（从异常消息里找 "retry_after=Ns" 标记；rune 索引统一）
public func retryAfterFromMessage(e: Exception): Option<Float64> {
    let msg = "${e}"
    let rs = msg.toRuneArray()
    let marker = "retry_after=".toRuneArray()
    var i = 0
    let n = rs.size
    while (i + marker.size <= n) {
        var matched = true
        for (k in 0..marker.size) {
            if (rs[i + k] != marker[k]) {
                matched = false
                break
            }
        }
        if (matched) {
            var j = i + marker.size
            var num = StringBuilder()
            while (j < n && isDigitRuneRel(rs[j])) {
                num.append(rs[j])
                j += 1
            }
            if (num.toString().size > 0) {
                return Some(Float64(parseIntRel(num.toString())))
            }
            return None
        }
        i += 1
    }
    None
}

func isDigitRuneRel(r: Rune): Bool {
    r >= r'0' && r <= r'9'
}

func parseIntRel(s: String): Int64 {
    Int64.parse(s)
}
