package ppc_executors

/*
 * 执行器基础设施（M3 / T3.6）。
 *
 * 对齐 Python: src/executors/base.py + chapter_types.py。
 *  - ExecutionMetrics / ExecutionResult：统一执行结果
 *  - ExecutorConfig：并发/重试/输出
 *  - SynthFunc：合成引擎注入抽象（对齐 TTSEngine.synthesize_segmented
 *    的单段语义；闭包注入便于 mock 测试与多后端——fallback 原则：
 *    真实 EdgeTtsClient 与离线 mock 均可实现）
 */

import std.collection.ArrayList

// ============================ 执行结果 ============================

public struct ExecutionMetrics {
    public var durationSec: Float64 = 0.0
    public var bytesProcessed: Int64 = 0
    public var segments: Int64 = 0
    public var retries: Int64 = 0

    public init() {}
}

public struct ExecutionResult {
    public let success: Bool
    public let output: Option<String>
    public let error: Option<String>
    public let errorCode: Option<String>
    public let metrics: ExecutionMetrics

    public init(success: Bool, output!: Option<String> = None, error!: Option<String> = None,
        errorCode!: Option<String> = None, metrics!: ExecutionMetrics = ExecutionMetrics()) {
        this.success = success
        this.output = output
        this.error = error
        this.errorCode = errorCode
        this.metrics = metrics
    }

    public static func ok(output: String, metrics!: ExecutionMetrics = ExecutionMetrics()): ExecutionResult {
        ExecutionResult(true, output: Some(output), metrics: metrics)
    }

    public static func fail(error: String, errorCode!: String = "EXECUTION_FAILED"): ExecutionResult {
        ExecutionResult(false, error: Some(error), errorCode: Some(errorCode))
    }
}

// ============================ 执行器配置 ============================

public class ExecutorConfig {
    public var voice: String = "zh-CN-XiaoxiaoNeural"
    public var concurrency: Int64 = 4
    public var maxRetries: Int64 = 3
    public var retryBaseDelayMs: Float64 = 500.0
    public var segmentMaxLength: Int64 = 800
    public var segmentMinLength: Int64 = 100
    public var checkpointInterval: Int64 = 5 // 每 N 个任务落盘一次
    public var quarantineDelaySec: Float64 = 300.0
    public var outputFormat: String = "mp3"
    public var writeSrt: Bool = true
    public var keepSegmentCache: Bool = false // 合并后保留 .segs 段缓存（对齐 --keep-segment-cache）
    public var stripAttribution: Bool = false // 剥离「XX说道：」归属语（对齐 --strip-attribution）
    public var unlimitedRetry: Bool = false // 单文件模式无限重试（对齐 --one）
    public var rampUpSecs: Float64 = 0.0 // 并发预热秒数：信号量从 1 渐进到 concurrency（对齐 --ramp-up）

    public init() {}
}

// ============================ 合成引擎抽象 ============================

/*
 * 单段合成结果（对齐 engines.SynthesisResult 的核心字段）。
 */
public struct SegmentSynth {
    public let audio: Array<UInt8>
    public let boundaries: ArrayList<(String, Int64, Int64, String)> // (kind, offset, duration, text)

    public init(audio: Array<UInt8>, boundaries: ArrayList<(String, Int64, Int64, String)>) {
        this.audio = audio
        this.boundaries = boundaries
    }
}

/*
 * 合成函数抽象：文本 → 段结果。
 * 真实实现包装 EdgeTtsClient.synthesize；测试用静音帧 mock（离线可测）。
 */
public type SynthFunc = (String) -> SegmentSynth

// ============================ 章节类型（对齐 chapter_types.py） ============================

public struct ChapterInfo {
    public let title: String
    public let startLine: Int64
    public let endLine: Int64

    public init(title: String, startLine: Int64, endLine: Int64) {
        this.title = title
        this.startLine = startLine
        this.endLine = endLine
    }

    public func lineCount(): Int64 {
        endLine - startLine
    }
}

public struct VolumeInfo {
    public let index: Int64
    public let title: String
    public let chapterRange: (Int64, Int64) // [start, end) 章索引

    public init(index: Int64, title: String, chapterRange: (Int64, Int64)) {
        this.index = index
        this.title = title
        this.chapterRange = chapterRange
    }
}
