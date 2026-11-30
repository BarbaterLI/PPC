package ppc_executors

/*
 * TTS 执行器（M3 / T3.6 核心）。
 *
 * 对齐 Python: src/executors/tts_executor.py 的主链路（单任务视图）：
 *   读文本(自动编码) → 空检查 → 分段(ppc_text) → 逐段合成(注入 SynthFunc +
 *   executeWithCircuitRetry 熔断重试) → 段音频零解码拼接 → SRT(SubMaker) →
 *   checkpoint 段级推进/完成标记 → 失败隔离(QuarantineQueue)
 * 断点续传：checkpoint.completedSegments 之前的段跳过（复用已写段文件）。
 * 中断恢复不重复合成（G3 门验收）。
 * 并发渐进/UA 健康等 12.x 增强在仓颉版以可靠性包的熔断+限流承接。
 */

import std.collection.ArrayList
import std.fs.File
import std.fs.Directory
import std.fs.exists
import std.fs.remove
import std.fs.removeIfExists
import std.time.DateTime
import std.sync.Semaphore
import std.sync.AtomicInt64
import ppc_audio.concatMp3Files
import ppc_engines.SubMaker
import ppc_reliability.CircuitBreaker
import ppc_reliability.RetryPolicy
import ppc_reliability.createTtsCircuitBreaker
import ppc_reliability.executeWithCircuitRetry
import ppc_reliability.createTtsRetryPolicy
import ppc_text.TextSegmenter
import ppc_text.trimSpaces
import ppc_text.stripAttribution
import std.convert.Parsable
import ppc_utils.readTextAuto

public class TTSExecutor {
    private let config: ExecutorConfig
    private let synth: SynthFunc
    public let checkpoint: CheckpointData
    private let breaker: CircuitBreaker
    private let retryPolicy: RetryPolicy
    public let quarantine: QuarantineQueue
    public var totalRetries: Int64 = 0

    public init(synth: SynthFunc, config!: ExecutorConfig = ExecutorConfig(),
        checkpoint!: CheckpointData, retryPolicy!: Option<RetryPolicy> = None) {
        this.config = config
        this.synth = synth
        this.checkpoint = checkpoint
        this.breaker = createTtsCircuitBreaker()
        this.retryPolicy = match (retryPolicy) {
            case Some(p) => p
            case None =>
                var p = RetryPolicy(createTtsRetryPolicy())
                p.config.maxRetries = if (config.unlimitedRetry) { 1000000 } else { config.maxRetries }
                p.config.baseDelay = config.retryBaseDelayMs / 1000.0
                p
        }
        this.quarantine = QuarantineQueue(delay: config.quarantineDelaySec)
    }

    /*
     * 执行单个任务：input(txt) → output(mp3 [+ srt])。
     * 返回 ExecutionResult（对齐 Python execute 的错误码：FILE_NOT_FOUND /
     * EMPTY_CONTENT / TTS_EXECUTION_FAILED）。
     */
    public func execute(inputPath: String, outputPath: String): ExecutionResult {
        let startMs = nowMsExec()
        let taskId = makeTaskId(inputPath, this.config.voice)
        // 断点续传：已完成 → 直接成功返回
        if (this.checkpoint.isCompleted(taskId)) {
            if (exists(outputPath)) {
                return ExecutionResult.ok(outputPath)
            }
            // 输出被删 → 重新执行（回退路径）
        }
        // 隔离期内 → 跳过（防失败风暴）
        if (this.quarantine.isQuarantined(taskId)) {
            return ExecutionResult.fail("任务处于失败隔离期", errorCode: "QUARANTINED")
        }
        if (!exists(inputPath)) {
            return ExecutionResult.fail("输入文件不存在: ${inputPath}", errorCode: "FILE_NOT_FOUND")
        }
        let text = readTextAuto(inputPath).text
        if (trimSpaces(text).size == 0) {
            return ExecutionResult.fail("文本内容为空", errorCode: "EMPTY_CONTENT")
        }
        // --strip-attribution：剥掉「李明说道：」类归属语（对齐 Python）
        let srcText = if (this.config.stripAttribution) { stripAttribution(text) } else { text }
        // 分段
        let seg = TextSegmenter()
        let segments = seg.split(srcText, this.config.segmentMaxLength)
        if (segments.size == 0) {
            return ExecutionResult.fail("文本内容为空", errorCode: "EMPTY_CONTENT")
        }
        // 段工作目录（断点续传的段文件驻留地）
        let workDir = "${outputPath}.segs"
        if (!exists(workDir)) {
            Directory.create(workDir, recursive: true)
        }
        let cp = CheckpointTask(taskId, inputPath, outputPath)
        var m = ExecutionMetrics()
        m.segments = segments.size
        // 取已完成的段数（续传跳过）
        let doneSegs = match (this.checkpoint.get(taskId)) {
            case Some(t) => t.completedSegments
            case None => 0
        }
        if (doneSegs == 0) {
            this.checkpoint.upsert(cp)
        }
        var segFiles = ArrayList<String>()
        let subMaker = SubMaker()
        let segState = SegState()
        var lastErr: Option<String> = None
        // ---- 阶段 1：并发段合成（Semaphore 限流 = cfg.concurrency；对齐 Python asyncio 并发）----
        // 槽位结果（定长预分配，各 worker 写不同下标；SegmentSynth 含音频与 boundary）
        let segResults = Array<Option<SegmentSynth>>(segments.size, { _: Int64 => None })
        let segErrors = Array<Option<String>>(segments.size, { _: Int64 => None })
        let segDurations = Array<Float64>(segments.size, { _: Int64 => 0.0 })
        let workerCount = if (this.config.concurrency < 1) { 1 } else { this.config.concurrency }
        // --ramp-up 并发预热：初始 1 许可，渐进放行至全量（规避风控）
        let rampUp = this.config.rampUpSecs > 0.0 && workerCount > 1
        let sem = if (rampUp) { Semaphore(1) } else { Semaphore(workerCount) }
        var rampFuture: Option<Future<Unit>> = None
        if (rampUp) {
            let stepMs = Int64(this.config.rampUpSecs * 1000.0 / Float64(workerCount - 1))
            let releases = workerCount - 1
            let semRef = sem
            rampFuture = Some(spawn {
                var k = 0
                while (k < releases) {
                    sleepMsExec(stepMs)
                    semRef.release()
                    k += 1
                }
            })
        }
        let doneCounter = AtomicInt64(0)
        let futures = ArrayList<Future<Unit>>()
        for (i in 0..segments.size) {
            let segPath = "${workDir}/seg${i}.${this.config.outputFormat}"
            let skipExisting = i < doneSegs && exists(segPath)
            if (skipExisting) {
                continue // 续传：已有段文件，阶段 2 复用
            }
            let idx = i
            let segText = segments[i]
            let fut = spawn {
                sem.acquire()
                try {
                    let out = executeWithCircuitRetry(this.breaker, this.retryPolicy, "tts-seg-${idx}", { =>
                        match (this.safeSynth(segText)) {
                            case Some(r) =>
                                removeIfExistsSeg(segPath)
                                let f = File.create(segPath)
                                try {
                                    f.write(r.audio)
                                } finally {
                                    f.close()
                                }
                                let durMs = Float64(r.audio.size) * 8.0 / 48000.0 * 1000.0
                                writeSegMeta("${segPath}.meta", durMs, 0.0)
                                r
                            case None =>
                                throw IllegalArgumentException("TTSException: 合成无音频")
                        }
                    })
                    segResults[idx] = Some(out)
                    segDurations[idx] = Float64(out.audio.size) * 8.0 / 48000.0 * 1000.0
                    let _ = doneCounter.fetchAdd(1)
                } catch (e: Exception) {
                    segErrors[idx] = Some("${e}")
                } finally {
                    sem.release()
                }
            }
            futures.add(fut)
        }
        // 等待全部完成
        for (f in futures) {
            try {
                f.get()
            } catch (_: Exception) {
                ()
            }
        }
        match (rampFuture) {
            case Some(rf) =>
                try {
                    rf.get()
                } catch (_: Exception) {
                    ()
                }
            case None => ()
        }
        // ---- 阶段 2：按序组装（段文件顺序、SRT 偏移、checkpoint 推进）----
        for (i in 0..segments.size) {
            let segPath = "${workDir}/seg${i}.${this.config.outputFormat}"
            if (i < doneSegs && exists(segPath)) {
                segFiles.add(segPath)
                match (readSegMeta("${segPath}.meta")) {
                    case Some((durMs, _)) => segState.startMs += durMs
                    case None => segState.startMs += 0.0
                }
                continue
            }
            match (segErrors[i]) {
                case Some(e) =>
                    lastErr = Some(e)
                    break
                case None => ()
            }
            match (segResults[i]) {
                case Some(r) =>
                    segFiles.add(segPath)
                    // 累积字幕（偏移 = 已完成段总时长 + 段内 boundary 偏移）
                    let baseUs = Int64(segState.startMs * 10000.0)
                    for ((kind, off, dur, txt) in r.boundaries) {
                        subMaker.feed(kind, baseUs + off, dur, txt)
                    }
                    segState.startMs += segDurations[i]
                    // 段级 checkpoint 推进
                    this.checkpoint.advanceSegment(taskId)
                case None =>
                    lastErr = Some("seg ${i}: no result")
                    break
            }
        }
        // 失败 → 隔离并返回
        match (lastErr) {
            case Some(e) =>
                this.quarantine.quarantine(taskId, inputPath, e, m.segments)
                this.checkpoint.markFailed(taskId, e)
                return ExecutionResult.fail(e, errorCode: "TTS_EXECUTION_FAILED")
            case None => ()
        }
        // 拼接段音频（零解码）
        let concatRes = concatMp3Files(segFiles.toArray(), outputPath)
        if (!concatRes.success) {
            // 回退：单段直接拷贝
            if (segFiles.size == 1) {
                let bytes = File.readFrom(segFiles[0])
                removeIfExists(outputPath)
                let f = File.create(outputPath)
                try {
                    f.write(bytes)
                } finally {
                    f.close()
                }
            } else {
                let e = "段拼接失败（${segFiles.size} 段）"
                this.checkpoint.markFailed(taskId, e)
                return ExecutionResult.fail(e, errorCode: "MERGE_FAILED")
            }
        }
        // SRT
        if (this.config.writeSrt) {
            let srtPath = outputPath[0..(outputPath.size - 4)] + ".srt"
            let sub = subMaker.getSrt()
            removeIfExists(srtPath)
            let f = File.create(srtPath)
            try {
                f.write(sub.toArray())
            } finally {
                f.close()
            }
        }
        this.checkpoint.markCompleted(taskId)
        this.quarantine.remove(taskId)
        // --keep-segment-cache 未开启时清理段工作目录（对齐 Python 默认清理）
        if (!this.config.keepSegmentCache) {
            try {
                if (exists(workDir)) {
                    remove(workDir, recursive: true)
                }
            } catch (_: Exception) {
                // 清理失败不影响主流程
            }
        }
        m.durationSec = Float64(nowMsExec() - startMs) / 1000.0
        if (exists(outputPath)) {
            m.bytesProcessed = File.readFrom(outputPath).size
        }
        ExecutionResult.ok(outputPath, metrics: m)
    }

    // 任务 ID（与 execute 内部一致，供批处理层判断断点）
    public func taskIdFor(inputPath: String): String {
        makeTaskId(inputPath, this.config.voice)
    }

    // 合成包装：异常 → None（重试层接管）
    func safeSynth(text: String): Option<SegmentSynth> {
        try {
            return Some(this.synth(text))
        } catch (_: Exception) {
            return None
        }
    }
}

func nowMsExec(): Int64 {
    DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()
}

// ============================ 段元数据（续传 SRT 支撑） ============================

// (durationMs, segStartMs)
func readSegMeta(path: String): Option<(Float64, Float64)> {
    if (!exists(path)) {
        return None
    }
    let text = String.fromUtf8(File.readFrom(path))
    let parts = text.split(",")
    if (parts.size == 2) {
        try {
            return Some((Float64.parse(parts[0]), Float64.parse(parts[1])))
        } catch (_: Exception) {
            return None
        }
    }
    None
}

func writeSegMeta(path: String, durationMs: Float64, segStartMs: Float64): Unit {
    removeIfExists(path)
    let f = File.create(path)
    try {
        f.write("${durationMs},${segStartMs}".toArray())
    } finally {
        f.close()
    }
}

// 跨段可变状态（lambda 捕获需引用语义）
class SegState {
    public var startMs: Float64 = 0.0
}


// 段文件删除辅助（并发路径用；失败静默）
func removeIfExistsSeg(path: String): Unit {
    try {
        if (exists(path)) {
            remove(path, recursive: true)
        }
    } catch (_: Exception) {
        ()
    }
}


// 毫秒休眠（ramp-up 渐进释放用）
func sleepMsExec(ms: Int64): Unit {
    sleep(Duration.millisecond * ms)
}
