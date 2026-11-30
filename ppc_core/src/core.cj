package ppc_core

/*
 * ppc_core —— 结果类型、异常体系、事件总线（M1 / T1.1）。
 *
 * 全部其余包的公共底座；不依赖任何工程内其他包（对齐计划第 7 章依赖图）。
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.collection.concurrent.ConcurrentHashMap
import std.sync.ReentrantMutex
import std.time.DateTime

// ================================ Result ================================

/*
 * 结果类型：可失败操作的显式返回值（避免异常用于常规控制流）。
 * E 约束为 Exception 以便与 try/catch 互操作。
 */
public enum Result<T> {
    | Ok(T)
    | Err(Exception)

    public func isOk(): Bool {
        match (this) {
            case Ok(_) => true
            case Err(_) => false
        }
    }

    public func isErr(): Bool {
        !this.isOk()
    }

    // 取值；Err 时抛出内部异常
    public func getOrThrow(): T {
        match (this) {
            case Ok(v) => return v
            case Err(e) => throw e
        }
    }

    // 取值；Err 时返回默认值
    public func getOrDefault(dft: T): T {
        match (this) {
            case Ok(v) => return v
            case Err(_) => return dft
        }
    }

    // 错误转消息（Ok 时返回 None）
    public func errMsg(): ?String {
        match (this) {
            case Ok(_) => return None
            case Err(e) => return Some(e.message)
        }
    }

    // 映射成功值
    public func map<U>(f: (T) -> U): Result<U> {
        match (this) {
            case Ok(v) => return Ok(f(v))
            case Err(e) => return Err(e)
        }
    }

    // 链式失败恢复
    public func recover(f: (Exception) -> T): Result<T> {
        match (this) {
            case Ok(v) => return Ok(v)
            case Err(e) => return Ok(f(e))
        }
    }
}

// 将可能抛异常的调用转为 Result
public func runCatching<T>(f: () -> T): Result<T> {
    try {
        return Ok(f())
    } catch (e: Exception) {
        return Err(e)
    }
}

// ================================ 异常体系 ================================

/*
 * PPC 异常基类：携带错误码与机器可读上下文。
 * 子类按包域划分，对应 Python 参照实现的异常模块层级。
 */
public open class PpcException <: Exception {
    public let code: String // 如 "CONFIG.SCHEMA_INVALID"
    public let context: HashMap<String, String> // 结构化上下文（诊断用）

    public init(code: String, msg: String, context!: HashMap<String, String> = HashMap<String, String>()) {
        super(msg)
        this.code = code
        this.context = context
    }

    public func withContext(key: String, value: String): PpcException {
        this.context.add(key, value)
        return this
    }
}

// 配置域（ppc_config / ppc_yaml）
public class ConfigException <: PpcException {
    public init(msg: String, code!: String = "CONFIG.INVALID") {
        super(code, msg)
    }
}

// 引擎域（ppc_engines：TTS 协议、鉴权、后端）
public class TtsException <: PpcException {
    public init(msg: String, code!: String = "TTS.FAILED") {
        super(code, msg)
    }
}

// 网络域（HTTP/WS 传输）
public class NetworkException <: PpcException {
    public init(msg: String, code!: String = "NET.FAILED") {
        super(code, msg)
    }
}

// 音频域（ppc_audio：探测、合并、元数据）
public class AudioException <: PpcException {
    public init(msg: String, code!: String = "AUDIO.FAILED") {
        super(code, msg)
    }
}

// 文本域（ppc_text：分割、归一化、说话人）
public class TextException <: PpcException {
    public init(msg: String, code!: String = "TEXT.FAILED") {
        super(code, msg)
    }
}

// 执行器域（ppc_executors：批处理、检查点、隔离区）
public class ExecutorException <: PpcException {
    public init(msg: String, code!: String = "EXEC.FAILED") {
        super(code, msg)
    }
}

// 扩展域（ppc_extensions：清单、IPC、沙箱）
public class ExtensionException <: PpcException {
    public init(msg: String, code!: String = "EXT.FAILED") {
        super(code, msg)
    }
}

// ================================ 事件总线 ================================

// 事件：主题 + 结构化数据 + 单调序号
public class PpcEvent {
    public let topic: String
    public let data: HashMap<String, String>
    public let seq: Int64
    public let timestampMs: Int64

    init(topic: String, data: HashMap<String, String>, seq: Int64, timestampMs: Int64) {
        this.topic = topic
        this.data = data
        this.seq = seq
        this.timestampMs = timestampMs
    }
}

// 事件处理器：返回 false 表示处理失败（不影响其他订阅者）
public type EventHandler = (PpcEvent) -> Bool

/*
 * 进程内事件总线（发布/订阅）。
 *
 * - 主题支持精确匹配与前缀通配（"tts.*" 匹配 tts.segment、tts.error 等）；
 * - 发布同步扇出（与 Python 参照实现的同步回调语义一致；跨线程投递由
 *   订阅者自行 spawn）；
 * - 单个订阅者异常被隔离并计入失败计数，不中断其余订阅者。
 */
public class EventBus {
    private let exact = ConcurrentHashMap<String, ArrayList<EventHandler>>()
    private let wildcard = ConcurrentHashMap<String, ArrayList<EventHandler>>() // "tts.*" -> 前缀 "tts."
    private let mutex = ReentrantMutex()
    private var seqCounter = 0
    private var publishedCount = 0
    private var handlerFailures = 0

    public init() {}

    // 订阅精确主题
    public func subscribe(topic: String, handler: EventHandler): Unit {
        this.mutex.lock()
        try {
            if (topic.endsWith(".*")) {
                let list = this.getOrInit(this.wildcard, topic)
                list.add(handler)
            } else {
                let list = this.getOrInit(this.exact, topic)
                list.add(handler)
            }
        } finally {
            this.mutex.unlock()
        }
    }

    private func getOrInit(map: ConcurrentHashMap<String, ArrayList<EventHandler>>,
        key: String): ArrayList<EventHandler> {
        match (map.get(key)) {
            case Some(l) => return l
            case None =>
                let l = ArrayList<EventHandler>()
                map.put(key, l)
                return l
        }
    }

    // 发布事件：同步扇出到全部匹配订阅者
    public func publish(topic: String, data!: HashMap<String, String> = HashMap<String, String>()): Int64 {
        this.mutex.lock()
        let seq = this.seqCounter
        this.seqCounter += 1
        this.publishedCount += 1
        this.mutex.unlock()
        let ev = PpcEvent(topic, data, seq, nowMsCore())
        var delivered = 0
        // 精确匹配
        match (this.exact.get(topic)) {
            case Some(handlers) =>
                for (h in handlers.toArray()) {
                    if (this.invokeSafe(h, ev)) {
                        delivered += 1
                    }
                }
            case None => ()
        }
        // 前缀通配
        for ((pattern, handlers) in this.wildcard.iterator()) {
            let prefix = pattern[0..pattern.size - 1] // 去掉末尾 '*'
            if (topic.startsWith(prefix)) {
                for (h in handlers.toArray()) {
                    if (this.invokeSafe(h, ev)) {
                        delivered += 1
                    }
                }
            }
        }
        return delivered
    }

    private func invokeSafe(h: EventHandler, ev: PpcEvent): Bool {
        try {
            return h(ev)
        } catch (e: Exception) {
            this.mutex.lock()
            try {
                this.handlerFailures += 1
            } finally {
                this.mutex.unlock()
            }
            return false
        }
    }

    public func publishedCountValue(): Int64 {
        this.mutex.lock()
        try {
            return this.publishedCount
        } finally {
            this.mutex.unlock()
        }
    }

    public func handlerFailuresValue(): Int64 {
        this.mutex.lock()
        try {
            return this.handlerFailures
        } finally {
            this.mutex.unlock()
        }
    }
}

func nowMsCore(): Int64 {
    DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()
}
