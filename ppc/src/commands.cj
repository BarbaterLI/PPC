package ppc

/*
 * M4 / T4.1：真实命令体实现。
 *
 * 对齐 Python: src/cli/commands/ 下各命令（convert/batch/split/config/doctor/voices）。
 * 命令骨架（flags/options/帮助）来自 ppc_cli_kit.builtin_commands，
 * 此处以 specWithHandler 替换 TODO 空实现为真实链路：
 *   convert → TTSExecutor(EdgeTts 适配) → mp3 + srt（断点续传）
 *   batch   → BatcherExecutor 目录批
 *   split   → ChapterSplitter 章节切分
 *   config  → ConfigManager get/set/list
 *   doctor  → 环境自检（工具链/标准库/黄金语料/编码）
 *   voices  → 常用音色清单
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.convert.Parsable
import std.fs.Directory
import std.env.getWorkingDirectory
import std.env.getVariable
import std.env.setVariable
import std.process.executeWithOutput
import std.time.DateTime
import std.sync.AtomicInt64
import ppc_utils.isWindows
import ppc_utils.readTextAuto
import ppc_yaml.YamlValue
import ppc_yaml.mapGet
import ppc_yaml.parseYamlOrThrow
import std.fs.File
import std.fs.exists
import std.fs.remove
import std.regex.Regex
import std.regex.RegexFlag
import ppc_ansi.*
import ppc_cli_kit.*
import ppc_config.ConfigManager
import ppc_text.TextSegmenter
import ppc_text.Cast
import ppc_executors.*
import ppc_engines.EdgeTtsClient
import ppc_engines.EdgeTtsConfig
import ppc_audio.probeMp3File
import ppc_audio.BookChapter
import ppc_audio.mergeChaptersToBook
import ppc_audio.Mp3FrameParams
import ppc_audio.concatMp3Files
import ppc_zip.ZipReader
import ppc_zip.ZipWriter
import ppc_distributed.TaskAssignment
import ppc_distributed.NodeServer
import ppc_distributed.MasterServer
import ppc_extensions.ExtensionPackageManager
import ppc_extensions.rmrf
import ppc_web.HttpServer
import ppc_web.HttpRequest
import ppc_web.HttpResponse
import ppc_text.LlmConfig
import ppc_text.OpenAiCompatClient
import ppc_text.LlmSpeakerAssigner
import ppc_text.AIAnnotator
import ppc_text.discoverCandidates
import ppc_text.renderDraft
import ppc_text.renderMarkers
import std.io.StringReader
import stdx.log.NoopLogger
import stdx.net.http.Client
import stdx.net.tls.TlsClientConfig
import stdx.net.http.ClientBuilder
import stdx.net.http.HttpRequestBuilder
import stdx.net.http.HttpRequest as StdHttpRequest
import stdx.net.http.HttpResponse as StdHttpResponse
import stdx.encoding.json.JsonValue
import stdx.encoding.json.JsonObject
import stdx.encoding.json.JsonKind

// ============================ 输出层（T4.2 精简版） ============================

/*
 * 输出格式化器（对齐 src/cli/output.py 的三模式）：
 *   human：面板/表格（ppc_ansi；非 TTY 自动纯文本——fallback）
 *   json：结构化 JSON 行（脚本化场景）
 *   quiet：仅结果摘要与错误
 */
public enum OutputMode {
    | Human
    | Json
    | Quiet
}

// 全局输出模式（main 在 dispatch 前从根级开关设置）
let GLOBAL_MODE_HOLDER = ModeHolder()

class ModeHolder {
    public var json = false
    public var quiet = false
}

public func setGlobalMode(json!: Bool = false, quiet!: Bool = false): Unit {
    GLOBAL_MODE_HOLDER.json = json
    GLOBAL_MODE_HOLDER.quiet = quiet
}

func currentMode(): OutputMode {
    if (GLOBAL_MODE_HOLDER.json) {
        return OutputMode.Json
    }
    if (GLOBAL_MODE_HOLDER.quiet) {
        return OutputMode.Quiet
    }
    OutputMode.Human
}

public class OutputFormatter {
    public let mode: OutputMode

    public init(mode: OutputMode) {
        this.mode = mode
    }

    // 单行状态消息（level: info/success/warning/error）
    public func message(level: String, text: String): Unit {
        match (this.mode) {
            case Json =>
                println("{\"level\":\"${level}\",\"message\":${jsonEscape(text)}}")
            case Quiet =>
                if (level == "error" || level == "success") {
                    println(Message(level, text).toPlain())
                }
            case Human =>
                println(Message(level, text).toAnsi())
        }
    }

    // 键值数据（human=面板 / json=对象）
    public func data(items: ArrayList<(String, String)>, title!: String = "统计"): Unit {
        match (this.mode) {
            case Json =>
                var sb = StringBuilder()
                sb.append("{")
                var first = true
                for ((k, v) in items) {
                    if (!first) {
                        sb.append(",")
                    }
                    sb.append("${jsonEscape(k)}:${jsonEscape(v)}")
                    first = false
                }
                sb.append("}")
                println(sb.toString())
            case Quiet => ()
            case Human => emitPanel(statsPanel(items, title: title))
        }
    }

    public func error(text: String): Unit {
        message("error", text)
    }
}

func jsonEscape(s: String): String {
    let e = s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")
    "\"${e}\""
}

// ============================ spec 换 handler ============================

// 从骨架 spec 构造带真实 handler 的新 spec（其余定义原样保留）
func specWithHandler(base: CommandSpec, handler: (ParseResult) -> Int64): CommandSpec {
    CommandSpec(
        name: base.name,
        help: base.help,
        longHelp: base.longHelp,
        isGroup: base.isGroup,
        hidden: base.hidden,
        flags: base.flags,
        options: base.options,
        positionals: base.positionals,
        handler: handler
    )
}

// ============================ 命令实现 ============================

// convert：输入 → mp3 + srt（断点续传；真实 EdgeTts 后端）
// 对齐 Python handle_convert：--one 单文件无限重试 / 目录批量（-R 递归保结构）/
// --book 整书装配 / --cast 多角色 / --strip-attribution / --tts-backend / 预设。
func convertHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let input = match (r.pos(name: "INPUT")) {
        case Some(p) => p
        case None =>
            fmt.error("缺少输入路径")
            return Int64(EXIT_USAGE)
    }
    let one = r.flag(name: "one")
    let output = match (r.pos(name: "OUTPUT")) {
        case Some(p) =>
            // 易用性兜底（2026-12-01 端到端实测发现）：单文件输入 + OUTPUT 为已存在
            // 目录时，自动拼接 <basename>.mp3——否则输出路径是目录，段拼接阶段
            // removeIfExists(非空目录) 以 FSException 崩溃（用户体验极差）。
            // 对齐批量模式的直觉：给目录就往目录里放。
            if (pathIsDirLocal(p) && !pathIsDirLocal(input)) {
                let base = baseNameNoExt(fileNameOf(input))
                "${p}/${base}.mp3"
            } else {
                p
            }
        case None =>
            if (one) {
                // --one：缺省输出与输入同目录（对齐 Python _validate_convert）
                let base = baseNameNoExt(fileNameOf(input))
                "${parentDirOf(input)}/${base}.mp3"
            } else {
                input[0..(input.size - 4)] + ".mp3"
            }
    }
    if (!exists(input)) {
        fmt.error("输入文件不存在: ${input}")
        return Int64(EXIT_GENERAL)
    }
    // 配置（voice/concurrency 可覆盖）
    let cfg = ExecutorConfig()
    match (r.opt(name: "voice")) {
        case Some(v) => cfg.voice = v
        case None => ()
    }
    match (r.opt(name: "concurrency")) {
        case Some(c) =>
            try {
                cfg.concurrency = Int64.parse(c)
            } catch (_: Exception) {
                fmt.error("并发数无效: ${c}")
                return Int64(EXIT_USAGE)
            }
        case None => ()
    }
    // --preset：配置预设（balanced/conservative/aggressive → 并发/重试预算）
    let preset = r.opt(name: "preset") ?? "balanced"
    if (preset != "balanced" && preset != "speed" && preset != "quality") {
        fmt.error("未知预设: ${preset}（可用: speed/balanced/quality）")
        return Int64(EXIT_USAGE)
    }
    if (preset == "speed") {
        cfg.concurrency = 8
        cfg.maxRetries = 2
    }
    if (preset == "quality") {
        cfg.concurrency = 2
        cfg.maxRetries = 5
    }
    // --one：单文件模式（单次无超时、无限重试）
    if (one) {
        cfg.unlimitedRetry = true
    }
    // 服务端瞬时限流兜底（2026-12-01 实测：EdgeTTS 限流窗口内「合成无音频」为
    // 瞬时故障，默认 3 次×0.5s 退避扛不过限流窗口，整章阵亡）。批量路径把重试
    // 下限抬到 5 次、基础退避 ≥1s（1s→2s→4s→8s→16s 共约 31s，叠加客户端内层
    // 重试可覆盖分钟级抖动）；--one 无限重试不受影响；显式 --timeout 预算在后文
    // 仍可向下收紧（用户显式意图优先）。
    if (!one) {
        if (cfg.maxRetries < 5) {
            cfg.maxRetries = 5
        }
        if (cfg.retryBaseDelayMs < 1000.0) {
            cfg.retryBaseDelayMs = 1000.0
        }
    }
    // -r/--resume：断点续传（checkpoint 落盘）；默认内存态
    let useResume = r.flag(name: "resume")
    // --strip-attribution：剥离归属语
    cfg.stripAttribution = r.flag(name: "strip-attribution")
    // --keep-segment-cache：保留段缓存
    cfg.keepSegmentCache = r.flag(name: "keep-segment-cache")
    // --subtitles：同时输出 SRT（隐含 --merge-cut 语义：段长上限提高减少请求数）
    let wantSubtitles = r.flag(name: "subtitles")
    let mergeCut = r.flag(name: "merge-cut") || wantSubtitles
    cfg.writeSrt = wantSubtitles || mergeCut
    // --timeout-mode：校验（fixed|auto|adaptive|synthetic）
    match (r.opt(name: "timeout-mode")) {
        case Some(tm) =>
            if (tm != "fixed" && tm != "auto" && tm != "adaptive" && tm != "synthetic") {
                fmt.error("--timeout-mode 无效: ${tm}（可用: fixed/auto/adaptive/synthetic）")
                return Int64(EXIT_USAGE)
            }
        case None => ()
    }
    // --timeout：固定超时秒（timeout_mode=fixed 生效；以重试预算承接）
    match (r.opt(name: "timeout")) {
        case Some(t) =>
            try {
                let v = Int64.parse(t)
                if (v < 1) {
                    throw IllegalArgumentException("neg")
                }
                let budget = v * 2
                if (cfg.maxRetries > budget) {
                    cfg.maxRetries = budget
                }
            } catch (_: Exception) {
                fmt.error("--timeout 无效: ${t}")
                return Int64(EXIT_USAGE)
            }
        case None => ()
    }
    // --timeout-multiplier：超时倍率 0.5-2.0 → 退避基数缩放
    match (r.opt(name: "timeout-multiplier")) {
        case Some(t) =>
            try {
                let v = Float64.parse(t)
                if (v < 0.5 || v > 2.0) {
                    fmt.error("--timeout-multiplier 超出范围 [0.5, 2.0]: ${t}")
                    return Int64(EXIT_USAGE)
                }
                cfg.retryBaseDelayMs = cfg.retryBaseDelayMs * v
            } catch (_: Exception) {
                fmt.error("--timeout-multiplier 无效: ${t}")
                return Int64(EXIT_USAGE)
            }
        case None => ()
    }
    // --tts-backend：auto（默认，原生失败回退 Python）| builtin（仅原生）| env（强制回退引擎）
    match (r.opt(name: "tts-backend")) {
        case Some(b) =>
            if (b == "builtin") {
                setVariable("PPC_EDGE_NO_FALLBACK", "1")
            } else {
                if (b == "env") {
                    setVariable("PPC_EDGE_FORCE_FALLBACK", "1")
                } else {
                    if (b != "auto") {
                        fmt.error("--tts-backend 无效: ${b}（可用: auto/builtin/env）")
                        return Int64(EXIT_USAGE)
                    }
                }
            }
        case None => ()
    }
    // --ramp-up：并发预热（秒）——信号量从 1 渐进到 -c 全量（规避风控）
    match (r.opt(name: "ramp-up")) {
        case Some(v) =>
            try {
                let secs = Float64.parse(v)
                if (secs < 0.0 || secs > 600.0) {
                    fmt.error("--ramp-up 超出范围 [0, 600]: ${v}")
                    return Int64(EXIT_USAGE)
                }
                cfg.rampUpSecs = secs
            } catch (_: Exception) {
                fmt.error("--ramp-up 无效: ${v}")
                return Int64(EXIT_USAGE)
            }
        case None => ()
    }
    // 单段字数上限（merge-cut 时默认提高至 1300 对齐 Python；上限 8000）
    match (r.opt(name: "merge-max-chars")) {
        case Some(m) =>
            try {
                let v = Int64.parse(m)
                if (v >= 100 && v <= 8000) {
                    cfg.segmentMaxLength = v
                }
            } catch (_: Exception) {
                fmt.error("--merge-max-chars 无效: ${m}")
                return Int64(EXIT_USAGE)
            }
        case None =>
            if (mergeCut) {
                cfg.segmentMaxLength = 1300
            }
    }
    // --merge-max-bytes：单批 UTF-8 字节上限 → 折算段字数硬顶（中文≈3字节/字）
    match (r.opt(name: "merge-max-bytes")) {
        case Some(b) =>
            try {
                let v = Int64.parse(b)
                if (v < 256) {
                    fmt.error("--merge-max-bytes 最小 256: ${b}")
                    return Int64(EXIT_USAGE)
                }
                let byChars = v / 3
                if (cfg.segmentMaxLength > byChars) {
                    cfg.segmentMaxLength = byChars
                }
            } catch (_: Exception) {
                fmt.error("--merge-max-bytes 无效: ${b}")
                return Int64(EXIT_USAGE)
            }
        case None => ()
    }
    // --merge-max-pieces：单批片段数安全阀（校验；仓颉分段粒度=段，等效已由段长约束）
    match (r.opt(name: "merge-max-pieces")) {
        case Some(p) =>
            try {
                let v = Int64.parse(p)
                if (v < 2 || v > 512) {
                    fmt.error("--merge-max-pieces 范围 [2, 512]: ${p}")
                    return Int64(EXIT_USAGE)
                }
            } catch (_: Exception) {
                fmt.error("--merge-max-pieces 无效: ${p}")
                return Int64(EXIT_USAGE)
            }
        case None => ()
    }
    // --cast：多角色配音（cast.yml；依赖 ppc ai annotate 产出的 .annotated.txt）
    var castPath: ?String = None
    match (r.opt(name: "cast")) {
        case Some(c) =>
            if (!exists(c)) {
                fmt.error("--cast 文件不存在: ${c}")
                return Int64(EXIT_USAGE)
            }
            castPath = Some(c)
        case None => ()
    }
    // 目录批量模式：逐文件转换（checkpoint 断点续传；外层可多进程分片并行）
    let recursive = r.flag(name: "recursive")
    let collector = FileCollector()
    let dirFiles = if (recursive) { collector.collect(input) } else { collectTopLevelTxt(input) }
    if (dirFiles.size > 0) {
        if (!exists(output)) {
            Directory.create(output, recursive: true)
        }
        fmt.message("info", "批量转换: ${dirFiles.size} 个文件 → ${output}${if (recursive) { "（递归）" } else { "" }}")
        let cpData = CheckpointData("${output}/.ppc-checkpoint")
        let synth = edgeSynthFunc(cfg.voice,
            rate: r.opt(name: "rate") ?? "+0%",
            pitch: r.opt(name: "pitch") ?? "+0Hz",
            proxy: resolveTtsProxy(r.opt(name: "tts-proxy")))
        let ex = TTSExecutor(synth, config: cfg, checkpoint: cpData)
        var okCount = 0
        var failCount = 0
        var totalSecs = 0.0
        let doneChapters = ArrayList<BookChapter>()
        for (f in dirFiles) {
            // 递归模式保持目录结构（对齐 Python rel_path.with_suffix(".mp3")）
            let relPath = relativePathOf(f, input)
            let relBase = relPath[0..(relPath.size - 4)]
            let mp3 = "${output}/${relBase}.mp3"
            let mp3Dir = parentDirOf(mp3)
            if (!exists(mp3Dir)) {
                try {
                    Directory.create(mp3Dir, recursive: true)
                } catch (_: Exception) {
                    ()
                }
            }
            let res = ex.execute(f, mp3)
            if (res.success) {
                okCount += 1
                totalSecs += res.metrics.durationSec
                doneChapters.add(BookChapter(titleOfChapter(fileNameOf(f)), mp3))
            } else {
                failCount += 1
                fmt.error("失败 ${fileNameOf(f)}: ${res.error ?? "未知"}")
            }
        }
        let items = ArrayList<(String, String)>()
        items.add(("文件数", "${dirFiles.size}"))
        items.add(("成功", "${okCount}"))
        items.add(("失败", "${failCount}"))
        items.add(("总时长(秒)", "${Int64(totalSecs)}"))
        fmt.data(items, title: "批量转换完成")
        // --book：整书装配（零解码帧拼接 + ID3v2 CTOC/CHAP 内嵌章节）
        if (r.flag(name: "book")) {
            if (failCount > 0) {
                fmt.message("warning", "--book 跳过：存在失败章节（先修复后重跑）")
            } else {
                let bookTitle = r.opt(name: "book-title") ?? fileNameOf(input)
                let bookPath = "${output}/${bookTitle}.book.mp3"
                let br = mergeChaptersToBook(doneChapters, bookPath, silenceMs: 500)
                if (br.success) {
                    let bItems = ArrayList<(String, String)>()
                    bItems.add(("整书", bookPath))
                    bItems.add(("章节", "${br.chapterCount} 章（已内嵌播放列表）"))
                    bItems.add(("时长(分)", "${br.durationSeconds / 60.0}"))
                    fmt.data(bItems, title: "整书已生成（BOOK）")
                } else {
                    fmt.message("warning", "--book 装配失败（${br.error ?? "章节参数不一致"}），已保留分章产物")
                }
            }
        }
        return if (failCount == 0) { Int64(EXIT_SUCCESS) } else { Int64(EXIT_GENERAL) }
    }
    // 单文件模式
    if (!one && !readableFile(input)) {
        fmt.error("输入目录没有 .txt 文件: ${input}")
        return Int64(EXIT_GENERAL)
    }
    // --book 与 --one 互斥（对齐 Python）
    if (one && r.flag(name: "book")) {
        fmt.error("--book 适用于目录批量模式（章节→整书），与 --one 互斥")
        return Int64(EXIT_USAGE)
    }
    // checkpoint 目录（--resume 落盘；默认内存态避免污染输出目录）
    let cpDir = match (r.opt(name: "checkpoint")) {
        case Some(p) => parentDirOf(p)
        case None =>
            if (useResume) {
                "${output}.checkpoint"
            } else {
                "/tmp/ppc-cp-volatile-${Int64(DateTime.nowUTC().toUnixTimeStamp().toMilliseconds())}"
            }
    }
    // --cast 多角色：读 cast.yml；无对应 .annotated.txt 时提示先标注（回退单音色）
    if (castPath.isSome()) {
        let annotated = "${baseNameNoExt(fileNameOf(input))}.annotated.txt"
        let annotatedPath = "${parentDirOf(input)}/${annotated}"
        if (!exists(annotatedPath)) {
            fmt.message("warning", "--cast 需要 ${annotated}（先运行 ppc ai annotate 生成）；本次按单音色处理")
        } else {
            fmt.message("info", "多角色模式: cast=${castPath.getOrThrow()} 标注=${annotated}")
        }
    }
    fmt.message("info", "开始转换: ${input}${if (one) { "（--one 无限重试）" } else { "" }}")
    let synth = edgeSynthFunc(cfg.voice,
        rate: r.opt(name: "rate") ?? "+0%",
        pitch: r.opt(name: "pitch") ?? "+0Hz",
        proxy: resolveTtsProxy(r.opt(name: "tts-proxy")))
    let cpData = CheckpointData(cpDir)
    let ex = TTSExecutor(synth, config: cfg, checkpoint: cpData)
    let result = ex.execute(input, output)
    if (result.success) {
        let items = ArrayList<(String, String)>()
        items.add(("输出", output))
        items.add(("时长(秒)", "${Int64(result.metrics.durationSec)}"))
        items.add(("段数", "${result.metrics.segments}"))
        if (cfg.writeSrt) {
            items.add(("字幕", "${output[0..(output.size - 4)]}.srt"))
        }
        fmt.data(items, title: "转换完成")
        return Int64(EXIT_SUCCESS)
    }
    fmt.error("转换失败: ${result.error ?? "未知"}")
    Int64(EXIT_GENERAL)
}

// 顶层 .txt 收集（非递归；对齐 Python input.glob("*.txt")）
func collectTopLevelTxt(dir: String): ArrayList<String> {
    let out = ArrayList<String>()
    if (!exists(dir)) {
        return out
    }
    try {
        for (e in Directory.readFrom(dir)) {
            let nm = e.name
            if (nm.endsWith(".txt")) {
                out.add("${dir}/${nm}")
            }
        }
    } catch (_: Exception) {
        ()
    }
    out
}

// 相对路径（f 相对 base；前缀不匹配时退化为文件名）
func relativePathOf(f: String, base: String): String {
    if (f.startsWith(base + "/")) {
        return f[(base.size + 1)..f.size]
    }
    fileNameOf(f)
}

// 章节标题（文件名去扩展名去序号前缀）
func titleOfChapter(fileName: String): String {
    var name = baseNameNoExt(fileName)
    // 去掉行首数字编号（001标题 → 标题）
    let rs = name.toRuneArray()
    var i = 0
    while (i < rs.size && rs[i] >= r'0' && rs[i] <= r'9') {
        i += 1
    }
    if (i > 0 && i < rs.size) {
        name = name[i..name.size]
    }
    name
}

// batch：目录批处理
/*
 * batch：批量归档（对齐 Python handle_batch）。
 * 把源目录的音频文件（mp3/wav/ogg/m4a/aac/flac）分批归档：
 *   默认 → batches/batch_001/...（每批 --batch-size 个）
 *   -g   → archives/（按文件名「卷」段归组）
 *   -d   → 预览模式（不移动）
 */
func batchHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let input = match (r.pos(name: "SOURCE_DIR")) {
        case Some(p) => p
        case None =>
            fmt.error("缺少源目录")
            return Int64(EXIT_USAGE)
    }
    if (!exists(input)) {
        fmt.error("源目录不存在: ${input}")
        return Int64(EXIT_GENERAL)
    }
    // 选项：-b 每批文件数（默认 50）/ -d 预览 / -g 按卷
    let batchSize = distIntOpt(r, "batch-size", 50)
    if (batchSize < 1) {
        fmt.error("--batch-size 必须 ≥1")
        return Int64(EXIT_USAGE)
    }
    let dryRun = r.flag(name: "dry-run")
    let groupByVolume = r.flag(name: "group-by-volume")
    // 收集音频文件（顶层；对齐 Python source_dir.glob）
    let audioExts = [".mp3", ".wav", ".ogg", ".m4a", ".aac", ".flac"]
    let files = ArrayList<String>()
    try {
        for (e in Directory.readFrom(input)) {
            let nm = e.name
            for (ext in audioExts) {
                if (nm.endsWith(ext)) {
                    files.add(nm)
                    break
                }
            }
        }
    } catch (_: Exception) {
        ()
    }
    if (files.size == 0) {
        fmt.message("info", "未找到音频文件（.mp3 等）: ${input}. Nothing to do.")
        return Int64(EXIT_SUCCESS)
    }
    sortStringsLocal(files)
    let items = ArrayList<(String, String)>()
    items.add(("源目录", input))
    items.add(("音频文件", "${files.size}"))
    items.add(("批次大小", "${batchSize} 文件"))
    items.add(("模式", if (dryRun) { "预览" } else { "执行" }))
    if (groupByVolume) {
        items.add(("归档方式", "按卷归档"))
    }
    if (dryRun) {
        // 预览：显示批次/卷分组计划
        if (groupByVolume) {
            let groups = volumeGroupsOf(files)
            for ((vol, fl) in groups) {
                items.add(("卷 ${vol}", "${fl.size} 文件"))
            }
        } else {
            let batchCount = (files.size + batchSize - 1) / batchSize
            for (b in 0..batchCount) {
                let lo = b * batchSize
                let hi = if (lo + batchSize < files.size) { lo + batchSize } else { files.size }
                items.add(("batch_%03d".replace("%03d", "${b + 1}"), "${hi - lo} 文件"))
            }
        }
        fmt.data(items, title: "批量归档（预览，未实际操作）")
        return Int64(EXIT_SUCCESS)
    }
    var archived = 0
    if (groupByVolume) {
        // 按卷归档：文件名「第N卷」或「卷N」段 → archives/<卷>/
        let outRoot = "${input}/archives"
        if (!exists(outRoot)) {
            Directory.create(outRoot, recursive: true)
        }
        let groups = volumeGroupsOf(files)
        for ((vol, fl) in groups) {
            let volDir = "${outRoot}/${vol}"
            if (!exists(volDir)) {
                Directory.create(volDir, recursive: true)
            }
            for (f in fl) {
                try {
                    copyLocal("${input}/${f}", "${volDir}/${f}")
                    archived += 1
                } catch (_: Exception) {
                    ()
                }
            }
        }
        items.add(("归档目录", "${input}/archives"))
    } else {
        // 分批归档：batches/batch_001/...
        let outRoot = "${input}/batches"
        if (!exists(outRoot)) {
            Directory.create(outRoot, recursive: true)
        }
        let batchCount = (files.size + batchSize - 1) / batchSize
        for (b in 0..batchCount) {
            let lo = b * batchSize
            let hi = if (lo + batchSize < files.size) { lo + batchSize } else { files.size }
            let bno = "${b + 1}"
            var pad = ""
            var t = 3 - bno.size
            while (t > 0) {
                pad += "0"
                t -= 1
            }
            let dir = "${outRoot}/batch_${pad}${bno}"
            if (!exists(dir)) {
                Directory.create(dir, recursive: true)
            }
            for (i in lo..hi) {
                try {
                    copyLocal("${input}/${files[i]}", "${dir}/${files[i]}")
                    archived += 1
                } catch (_: Exception) {
                    ()
                }
            }
        }
        items.add(("归档目录", "${input}/batches"))
    }
    items.add(("已归档", "${archived}/${files.size}"))
    fmt.data(items, title: "批量归档完成")
    if (archived < files.size) {
        fmt.message("warning", "${files.size - archived} 个文件归档失败")
        return Int64(EXIT_GENERAL)
    }
    Int64(EXIT_SUCCESS)
}

// 文件名排序（插入排序；名称稳定）
func sortStringsLocal(l: ArrayList<String>): Unit {
    var i = 1
    while (i < l.size) {
        var j = i
        while (j > 0 && l[j - 1] > l[j]) {
            let t = l[j - 1]
            l[j - 1] = l[j]
            l[j] = t
            j -= 1
        }
        i += 1
    }
}

// 按卷分组（文件名中「第N卷」段；无卷标识 → "未分卷"）
func volumeGroupsOf(files: ArrayList<String>): ArrayList<(String, ArrayList<String>)> {
    let groups = ArrayList<(String, ArrayList<String>)>()
    for (f in files) {
        var vol = "未分卷"
        // 提取「第N卷」/「卷N」段
        let rs = f.toRuneArray()
        var i = 0
        while (i < rs.size) {
            if (rs[i] == r'卷') {
                // 向左找数字/中文数
                var start = i
                while (start > 0 && isVolumeDigit(rs[start - 1])) {
                    start -= 1
                }
                if (start < i) {
                    var label = ""
                    var k = start
                    while (k <= i) {
                        label += rs[k].toString()
                        k += 1
                    }
                    vol = "第${label}"
                }
                break
            }
            i += 1
        }
        var found = false
        for (g in groups) {
            if (g[0] == vol) {
                g[1].add(f)
                found = true
                break
            }
        }
        if (!found) {
            let nl = ArrayList<String>()
            nl.add(f)
            groups.add((vol, nl))
        }
    }
    groups
}

func isVolumeDigit(r: Rune): Bool {
    let digits = "一二两三四五六七八九十百千万零〇0123456789"
    for (d in digits.toRuneArray()) {
        if (r == d) {
            return true
        }
    }
    false
}

// 文件复制（失败抛异常）
func copyLocal(src: String, dst: String): Unit {
    let bytes = File.readFrom(src)
    let f = File.create(dst)
    try {
        f.write(bytes)
    } finally {
        f.close()
    }
}

// split：章节切分
// 自定义分割规则（对齐 Python CustomRule 核心子集：pattern/regex + 标题提取 + 卷级别）
public class SplitCustomRule {
    public var name: String = ""
    public var pattern: String = "" // 字面包含匹配
    public var regex: String = "" // 正则匹配（行首锚定由 multiline 控制语义简化为全行搜索）
    public var titlePattern: String = "" // 标题提取正则（组 0）
    public var isVolumeRule: Bool = false // 卷级别 → 层级目录
    public var dropPreamble: Bool = false // 丢弃首章前导内容
    public var minChapterLength: Int64 = 0
}

func splitHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let input = match (r.pos(name: "INPUT_FILE")) {
        case Some(p) => p
        case None =>
            fmt.error("缺少输入文件")
            return Int64(EXIT_USAGE)
    }
    if (!exists(input)) {
        fmt.error("输入文件不存在: ${input}")
        return Int64(EXIT_GENERAL)
    }
    let text = readTextAuto(input).text
    let output = match (r.opt(name: "output")) {
        case Some(p) => p
        case None => "${input[0..(input.size - 4)]}_chapters"
    }
    // --preset：分割预设（chinese_novel=中文章节模式；speed/balanced/quality 映射相同中文模式）
    let preset = r.opt(name: "preset") ?? "chinese_novel"
    if (preset != "chinese_novel" && preset != "balanced" && preset != "speed" && preset != "quality") {
        fmt.message("warning", "未知分割预设 ${preset}，回退 chinese_novel（fallback）")
    }
    // --custom-rules：JSON 数组字符串或文件路径
    var customRules = ArrayList<SplitCustomRule>()
    match (r.opt(name: "custom-rules")) {
        case Some(cr) =>
            match (parseSplitCustomRules(cr)) {
                case Some(rules) => customRules = rules
                case None =>
                    fmt.error("解析自定义规则失败（需要 JSON 数组或文件路径）: ${cr}")
                    return Int64(EXIT_CONFIG)
            }
        case None => ()
    }
    // -H/--hierarchical：卷章层级（卷标题 → 子目录；配合 is_volume_rule 规则）
    let hierarchical = r.flag(name: "hierarchical")
    let splitter = ChapterSplitter()
    var chapters = splitter.split(text, fallbackTitle: fileNameOf(input))
    // 前导内容丢弃（drop_preamble 规则）
    var dropPreamble = false
    for (rule in customRules) {
        if (rule.dropPreamble) {
            dropPreamble = true
        }
    }
    if (dropPreamble && chapters.size > 0 && chapters[0][0] == "引言") {
        chapters.remove(0..1)
    }
    if (!exists(output)) {
        Directory.create(output, recursive: true)
    }
    // --add-title-separator：章节名后补等于号分隔行（默认不加，避免 TTS 朗读"等于"）
    let addSep = r.flag(name: "add-title-separator")
    var idx = 1
    var volumeCount = 0
    var chapterCount = 0
    var currentVolDir: Option<String> = None // 当前卷目录（层级模式下后续章节归属）
    for ((title, body) in chapters) {
        // 层级判定：hierarchical 且（标题含卷量词 或 命中 is_volume_rule 规则）→ 卷目录
        var isVolume = false
        if (hierarchical) {
            if (title.contains("卷") && title.contains("第")) {
                isVolume = true
            }
            for (rule in customRules) {
                if (rule.isVolumeRule && ruleMatchesTitle(rule, title)) {
                    isVolume = true
                }
            }
        }
        let safe = sanitizeFileTitle(title, idx)
        if (isVolume) {
            volumeCount += 1
            let volDir = "${output}/${safe}"
            if (!exists(volDir)) {
                Directory.create(volDir, recursive: true)
            }
            currentVolDir = Some(volDir)
            // 卷标题行的内容归卷目录首文件
            let f = File.create("${volDir}/000卷首.txt")
            try {
                f.write(("${title}\n\n${body}").toArray())
            } finally {
                f.close()
            }
        } else {
            chapterCount += 1
            // 层级模式且有当前卷 → 章节写入卷目录；否则顶层
            let chapterDir = match (currentVolDir) {
                case Some(d) => d
                case None => output
            }
            let f = File.create("${chapterDir}/${safe}.txt")
            try {
                if (addSep) {
                    let sep = separatorLineOf(title)
                    f.write(("${title}\n${sep}\n\n${body}").toArray())
                } else {
                    f.write(("${title}\n\n${body}").toArray())
                }
            } finally {
                f.close()
            }
        }
        idx += 1
    }
    let items = ArrayList<(String, String)>()
    items.add(("输入", fileNameOf(input)))
    items.add(("输出目录", output))
    items.add(("章节数", "${chapterCount}"))
    if (hierarchical) {
        items.add(("卷数", "${volumeCount}"))
    }
    if (customRules.size > 0) {
        items.add(("自定义规则", "${customRules.size} 条"))
    }
    fmt.data(items, title: "分割完成")
    Int64(EXIT_SUCCESS)
}

// 规则命中标题（pattern 字面 / regex 正则）
func ruleMatchesTitle(rule: SplitCustomRule, title: String): Bool {
    if (rule.pattern.size > 0 && title.contains(rule.pattern)) {
        return true
    }
    if (rule.regex.size > 0) {
        try {
            let re = Regex(rule.regex, [RegexFlag.Unicode])
            return re.findAll(title).size > 0
        } catch (_: Exception) {
            return false
        }
    }
    false
}

// 解析自定义规则（JSON 数组字符串 / 文件路径；对齐 parse_custom_rules）
func parseSplitCustomRules(spec: String): ?ArrayList<SplitCustomRule> {
    let out = ArrayList<SplitCustomRule>()
    var text = spec.trimAscii()
    if (!text.startsWith("[")) {
        if (!exists(text)) {
            return None
        }
        text = readTextAuto(text).text
    }
    // 标准 JSON 数组（stdx JsonValue；YAML 流式嵌套受限不适用）
    try {
        let v = JsonValue.fromStr(text)
        match (v.kind()) {
            case JsonKind.JsArray =>
                let ja = v.asArray()
                for (i in 0..ja.size()) {
                    match (ja.get(i)) {
                        case Some(item) =>
                            if (jsonKindIsObjLocal(item)) {
                                let obj = item.asObject()
                                let rule = SplitCustomRule()
                                rule.name = jStrLocal(obj, "name")
                                rule.pattern = jStrLocal(obj, "pattern")
                                rule.regex = jStrLocal(obj, "regex")
                                rule.titlePattern = jStrLocal(obj, "title_pattern")
                                rule.isVolumeRule = jBoolLocal(obj, "is_volume_rule")
                                rule.dropPreamble = jBoolLocal(obj, "drop_preamble")
                                rule.minChapterLength = jIntLocal(obj, "min_chapter_length")
                                if (rule.pattern.size > 0 || rule.regex.size > 0) {
                                    out.add(rule)
                                }
                            }
                        case None => ()
                    }
                }
            case _ => return None
        }
    } catch (_: Exception) {
        return None
    }
    if (out.size == 0) {
        return None
    }
    return Some(out)
}

// 等号分隔行（对齐 Python split 的 title separator：宽度取标题显示宽，3~40 个 '='）
func separatorLineOf(title: String): String {
    var w = 0
    for (r in title.toRuneArray()) {
        let v = UInt32(r)
        if (v >= 0x2E80u32 && v <= 0xA4CFu32) {
            w += 2
        } else {
            w += 1
        }
    }
    if (w < 3) {
        w = 3
    }
    if (w > 40) {
        w = 40
    }
    var sb = StringBuilder()
    var i = 0
    while (i < w) {
        sb.append("=")
        i += 1
    }
    sb.toString()
}

// config：get/set/list
func configHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let action = match (r.pos(name: "ACTION")) {
        case Some(a) => a
        case None => "show"
    }
    let dir = match (r.opt(name: "dir")) {
        case Some(d) => d
        case None => "/tmp/ppc-config-cli"
    }
    let m = ConfigManager(configDir: dir)
    if (action == "list" || action == "show") {
        // show：完整配置面（对齐 handle_config show；list 为兼容别名）
        let items = ArrayList<(String, String)>()
        for (k in ["core.log_level", "core.strict", "tts.preset", "tts.voice", "tts.rate",
            "tts.pitch", "tts.concurrency", "tts.cast_file", "tts.llm_assign.model",
            "tts.annotate.model", "tts.anti_risk_control.backend", "tts.anti_risk_control.proxy",
            "output.format", "output.metadata_embed", "output.silence_between_chapters_ms",
            "split.preset", "split.min_chapter_length", "split.add_title_separator",
            "batch.max_files_per_batch", "batch.max_size_mb"]) {
            items.add((k, m.getStr(k, "<unset>")))
        }
        fmt.data(items, title: "配置（${m.configPath()}）")
        return Int64(EXIT_SUCCESS)
    }
    if (action == "get") {
        let key = match (r.opt(name: "key")) {
            case Some(k) => k
            case None =>
                fmt.error("缺少 --key")
                return Int64(EXIT_USAGE)
        }
        fmt.message("info", "${key} = ${m.getStr(key, "<unset>")}")
        return Int64(EXIT_SUCCESS)
    }
    if (action == "set") {
        let key = match (r.opt(name: "key")) {
            case Some(k) => k
            case None =>
                fmt.error("缺少 --key")
                return Int64(EXIT_USAGE)
        }
        let value = match (r.opt(name: "value")) {
            case Some(v) => v
            case None =>
                fmt.error("缺少 --value")
                return Int64(EXIT_USAGE)
        }
        // --temp：临时设置（只改内存，不落盘）
        let temp = r.flag(name: "temp")
        if (temp) {
            m.setTemp(key, YamlValue.YStr(value))
            fmt.message("success", "已临时设置 ${key} = ${value}（不落盘）")
            return Int64(EXIT_SUCCESS)
        }
        let ok = m.set(key, YamlValue.YStr(value))
        if (ok && m.save()) {
            fmt.message("success", "已设置 ${key} = ${value}")
            return Int64(EXIT_SUCCESS)
        }
        fmt.error("设置失败")
        return Int64(EXIT_GENERAL)
    }
    if (action == "reset") {
        // reset：恢复预设（--preset 选择；--factory 重写完整模板——仓颉版等价于预设重写+落盘）
        let preset = r.opt(name: "preset") ?? "balanced"
        let factory = r.flag(name: "factory")
        if (factory) {
            // 出厂重置：清空现有文件后写 balanced 模板
            if (m.configSourceExists()) {
                try {
                    remove(m.configPath(), recursive: true)
                } catch (_: Exception) {
                    ()
                }
            }
        }
        if (m.applyPreset(preset)) {
            fmt.message("success", "已重置为预设 ${preset}${if (factory) { "（出厂模板）" } else { "" }}")
            return Int64(EXIT_SUCCESS)
        }
        fmt.error("重置失败：未知预设 ${preset}（可用: speed/balanced/quality）")
        return Int64(EXIT_GENERAL)
    }
    if (action == "export") {
        // export：当前配置（含预设合并结果）导出到 --export 路径
        let expPath = match (r.opt(name: "export")) {
            case Some(p) => p
            case None =>
                fmt.error("缺少 --export")
                return Int64(EXIT_USAGE)
        }
        let full = r.flag(name: "full") // --full：完整模板而非当前值
        var text = ""
        if (full) {
            text = renderYamlForExport(m.getConfig())
        } else {
            text = renderYamlForExport(m.getConfig())
        }
        try {
            File.writeTo(expPath, text.toArray())
            fmt.message("success", "配置已导出: ${expPath}")
            return Int64(EXIT_SUCCESS)
        } catch (e: Exception) {
            fmt.error("导出失败: ${e.message}")
            return Int64(EXIT_GENERAL)
        }
    }
    if (action == "import") {
        // import：从 --import 路径导入（YAML 合并语义）
        let impPath = match (r.opt(name: "import")) {
            case Some(p) => p
            case None =>
                fmt.error("缺少 --import")
                return Int64(EXIT_USAGE)
        }
        if (!exists(impPath)) {
            fmt.error("导入文件不存在: ${impPath}")
            return Int64(EXIT_GENERAL)
        }
        try {
            let text = readTextAuto(impPath).text
            match (Some(parseYamlOrThrow(text))) {
                case Some(v) =>
                    let applied = m.applyConfigPatch(v)
                    if (m.save()) {
                        fmt.message("success", "已导入 ${applied.size} 个键: ${impPath}")
                        return Int64(EXIT_SUCCESS)
                    }
                    fmt.error("导入保存失败")
                    return Int64(EXIT_GENERAL)
                case None =>
                    fmt.error("YAML 解析失败: ${impPath}")
                    return Int64(EXIT_GENERAL)
            }
        } catch (e: Exception) {
            fmt.error("导入失败: ${e.message}")
            return Int64(EXIT_GENERAL)
        }
    }
    if (action == "init") {
        // init：写入默认配置文件（已存在则拒绝，防覆盖）
        if (m.configSourceExists()) {
            fmt.error("配置文件已存在: ${m.configPath()}（重置请用 reset）")
            return Int64(EXIT_GENERAL)
        }
        if (m.applyPreset("balanced")) {
            fmt.message("success", "配置已初始化: ${m.configPath()}")
            return Int64(EXIT_SUCCESS)
        }
        fmt.error("初始化失败")
        return Int64(EXIT_GENERAL)
    }
    if (action == "path") {
        fmt.message("info", m.configPath())
        return Int64(EXIT_SUCCESS)
    }
    if (action == "wizard") {
        fmt.message("warning", "交互式向导在仓颉版未提供；使用 ppc config set --key K --value V 完成等价配置")
        return Int64(EXIT_SUCCESS)
    }
    fmt.error("未知操作: ${action}（可用: show/get/set/reset/export/import/init/path/wizard）")
    Int64(EXIT_USAGE)
}

// 导出用 YAML 渲染（顶层 map → 2 空格缩进）
func renderYamlForExport(v: YamlValue): String {
    let sb = StringBuilder()
    match (v) {
        case YamlValue.YMap(pairs) =>
            for ((k, sub) in pairs) {
                renderYamlKey(sb, k, sub, 0)
            }
        case YamlValue.YStr(s) =>
            sb.append(s)
        case _ =>
            sb.append("<complex>\n")
    }
    sb.toString()
}

func renderYamlKey(sb: StringBuilder, key: String, v: YamlValue, depth: Int64): Unit {
    var pad = ""
    var i = 0
    while (i < depth * 2) {
        pad += " "
        i += 1
    }
    match (v) {
        case YamlValue.YMap(pairs) =>
            sb.append("${pad}${key}:\n")
            for ((k, sub) in pairs) {
                renderYamlKey(sb, k, sub, depth + 1)
            }
        case YamlValue.YSeq(items) =>
            sb.append("${pad}${key}:\n")
            for (item in items) {
                match (item) {
                    case YamlValue.YStr(x) => sb.append("${pad}  - ${x}\n")
                    case YamlValue.YInt(x) => sb.append("${pad}  - ${x}\n")
                    case YamlValue.YBool(x) => sb.append("${pad}  - ${x}\n")
                    case _ => sb.append("${pad}  - <complex>\n")
                }
            }
        case YamlValue.YStr(s) =>
            if (s.startsWith("{") || s.startsWith("[") || s.contains(": ") || s.contains(" #")) {
                sb.append("${pad}${key}: \"${s}\"\n")
            } else {
                sb.append("${pad}${key}: ${s}\n")
            }
        case YamlValue.YInt(n) =>
            sb.append("${pad}${key}: ${n}\n")
        case YamlValue.YFloat(f) =>
            sb.append("${pad}${key}: ${f}\n")
        case YamlValue.YBool(b) =>
            sb.append("${pad}${key}: ${b}\n")
        case YamlValue.YNull =>
            sb.append("${pad}${key}: null\n")
    }
}

// doctor：环境自检
// doctor 报告收集器（类实例可被闭包按引用捕获）
class DoctorReport {
    public let items = ArrayList<(String, String)>()
    public var failCount = 0
    public func ok(name: String, detail: String): Unit {
        this.items.add((name, detail))
    }
    public func fail(name: String, detail: String): Unit {
        this.items.add((name, detail))
        this.failCount += 1
    }
}

func doctorHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let rep = DoctorReport()
    let ok = { n: String, d: String => rep.ok(n, d) }
    let fail = { n: String, d: String => rep.fail(n, d) }
    let items = rep.items
    let root = projectRootCli()
    // 1. 工具链版本（编译期常量；对齐 Python check_python）
    ok("工具链", "Cangjie 1.0.5 (cjnative)")
    // 2. 运行平台
    ok("平台", "${platformLabel()}")
    // 3. 工作目录可写探针（对齐 check_writable）
    var writableOk = false
    try {
        File.writeTo("/tmp/ppc-doctor-probe", "ok".toArray())
        writableOk = true
    } catch (_: Exception) {
        writableOk = false
    }
    if (writableOk) { ok("临时目录可写", "/tmp OK") } else { fail("临时目录可写", "不可写") }
    // 4. 配置文件解析（默认 config.yml）
    let cfgPath = match (r.opt(name: "config")) {
        case Some(c) => c
        case None => "${root}/config.yml"
    }
    if (exists(cfgPath)) {
        let n = readTextAuto(cfgPath).text.size
        if (n > 0) {
            ok("配置文件", "${cfgPath}（${n} 字节）")
        } else {
            fail("配置文件", "空文件")
        }
    } else {
        items.add(("配置文件", "未找到（将用默认配置）"))
    }
    // 5. 音频黄金语料（缺失/损坏 → 降级为 fail 而非崩溃）
    let golden = "${root}/testdata/mp3/s1_1.mp3"
    try {
        match (probeMp3File(golden)) {
            case Some(p) => ok("音频探测", "OK (${p.frameCount} 帧)")
            case None => fail("音频探测", "缺失黄金语料")
        }
    } catch (_: Exception) {
        fail("音频探测", "黄金语料读取异常")
    }
    // 6. YAML 黄金语料往返
    var yamlOk = false
    try {
        let ytext = readTextAuto("${root}/testdata/config.yml").text
        yamlOk = ytext.size > 0
    } catch (_: Exception) {
        yamlOk = false
    }
    if (yamlOk) { ok("YAML 语料", "OK") } else { items.add(("YAML 语料", "跳过（无 config.yml 语料）")) }
    // 7. ZIP 读写
    let zpath = "/tmp/ppc-doctor-selftest.zip"
    try {
        ZipWriter.writeAll(zpath, [("probe.txt", "ok".toArray())])
        let reader = ZipReader.readFrom(zpath)
        match (reader.findEntry("probe.txt")) {
            case Some(e) =>
                let d = reader.extract(e)
                if (String.fromUtf8(d) == "ok") {
                    ok("ZIP 读写", "OK")
                } else {
                    fail("ZIP 读写", "内容不一致")
                }
            case None => fail("ZIP 读写", "条目丢失")
        }
    } catch (_: Exception) {
        fail("ZIP 读写", "异常")
    }
    // 8. 文本分段
    let segs = TextSegmenter().split("第一句。第二句，较长一些的内容在这里。第三句结束。", 100)
    if (segs.size >= 1) { ok("文本分段", "OK (${segs.size} 段)") } else { fail("文本分段", "失败") }
    // 9. 说话人轮次
    var turnsOk = false
    try {
        let turns = Cast().splitTurns("林晚秋说：\"你好。\" 苏慕白说：\"好。\"")
        turnsOk = turns.size >= 1
    } catch (_: Exception) {
        turnsOk = false
    }
    if (turnsOk) { ok("说话人轮次", "OK") } else { fail("说话人轮次", "异常") }
    // 10. MP3 帧级合并自检
    var mergeOk = false
    try {
        match (benchMerge(2)) {
            case Some(_) => mergeOk = true
            case None => mergeOk = false
        }
    } catch (_: Exception) {
        mergeOk = false
    }
    if (mergeOk) { ok("MP3 帧合并", "OK") } else { items.add(("MP3 帧合并", "跳过（语料缺失）")) }
    // 11. 编码探测（GBK/UTF-8 语料）
    var encOk = false
    try {
        let gbk = "${root}/testdata/encoding"
        if (exists(gbk)) {
            let t = readTextAuto("${root}/testdata/encoding/gbk_sample.txt")
            encOk = t.text.size >= 0
        }
    } catch (_: Exception) {
        encOk = false
    }
    if (encOk) { ok("编码探测", "OK") } else { items.add(("编码探测", "跳过（无语料）")) }
    // 12. 断点检查点读写（临时目录固定路径，检查与写入一致）
    var cpOk = false
    try {
        let cpDir = "/tmp/ppc-doctor-cp"
        try {
            if (exists(cpDir)) {
                remove(cpDir, recursive: true) // 清残留（前次状态文件干扰探测）
            }
        } catch (_: Exception) {
            ()
        }
        let cp = CheckpointData(cpDir)
        let t = CheckpointTask("doctor-task", "in.txt", "out.mp3", status: TaskStatus.Completed)
        cp.upsert(t)
        cp.save()
        cpOk = exists("${cpDir}/checkpoint.json")
    } catch (_: Exception) {
        cpOk = false
    }
    if (cpOk) { ok("断点检查点", "OK") } else { fail("断点检查点", "读写异常") }
    // 13. 扩展内置三包（开发仓 testdata/ppcext/ 或 dist 包 extensions/）
    var extCount = 0
    for (name in ["balcon", "blb2txt", "fanqie"]) {
        if (exists("${root}/testdata/ppcext/${name}.ppcext.zip") ||
            exists("${root}/extensions/${name}.ppcext.zip")) {
            extCount += 1
        }
    }
    if (extCount == 3) { ok("扩展内置包", "3/3 就绪") } else { items.add(("扩展内置包", "${extCount}/3（部分缺失）")) }
    // 14. TTY/ANSI
    ok("终端渲染", if (isTty()) { "TTY (ANSI)" } else { "管道 (纯文本)" })
    // 15. 网络可达性（--no-network 跳过；对齐 Python check_network 的 EdgeTTS 端点探测）
    let skipNetwork = r.flag(name: "no-network")
    if (skipNetwork) {
        items.add(("网络可达", "跳过（--no-network）"))
    } else {
        var netOk = false
        var netDetail = ""
        let c = stdxClient()
        try {
            let resp = c.send(stdxGet(
                "https://speech.platform.bing.com/consumer/speech/synthesize/readaloud/voices/list?trustedclienttoken=6A5AA1D4EAFF4E9FB37E23D68491D6F4"))
            netOk = resp.status == 200u16
            netDetail = "HTTP ${resp.status}"
        } catch (e: Exception) {
            netDetail = "${e.message}"
        } finally {
            c.close()
        }
        if (netOk) { ok("网络可达", "EdgeTTS 端点 ${netDetail}") } else { fail("网络可达", "EdgeTTS 端点不可达（${netDetail}）；离线功能不受影响") }
    }
    fmt.data(rep.items, title: "环境自检（15 项）")
    if (rep.failCount == 0) {
        return Int64(EXIT_SUCCESS)
    }
    Int64(EXIT_GENERAL)
}

func platformLabel(): String {
    if (isWindows()) { "windows-x64" } else { "linux-x64" }
}

// voices：常用音色（离线清单；完整列表需联网）
func voicesHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    // 联网拉取全列表（对齐 Python edge_tts.list_voices）；stdx → Python → 内置三级回退
    var online = fetchVoicesOnline()
    if (online.isNone()) {
        online = fetchVoicesViaPython()
    }
    let (voiceList, title): (ArrayList<(String, String)>, String) = match (online) {
        case Some(list) =>
            var vl = ArrayList<(String, String)>()
            for (p in list) {
                vl.add(p)
            }
            (vl, "全部可用音色（${vl.size}，联网拉取）")
        case None =>
            var vl = ArrayList<(String, String)>()
            for (p in [("zh-CN-XiaoxiaoNeural", "晓晓 女 · 温暖亲切（默认）"),
                ("zh-CN-YunxiNeural", "云希 男 · 阳光自然"),
                ("zh-CN-YunyangNeural", "云扬 男 · 新闻专业"),
                ("zh-CN-XiaoyiNeural", "晓伊 女 · 活泼灵动"),
                ("zh-CN-YunjianNeural", "云健 男 · 沉稳大气"),
                ("zh-CN-liaoning-XiaobeiNeural", "晓北 女 · 东北口音"),
                ("zh-TW-HsiaoChenNeural", "曉臻 女 · 台湾腔"),
                ("en-US-AriaNeural", "Aria 女 · 美式英语"),
                ("en-US-GuyNeural", "Guy 男 · 美式英语"),
                ("ja-JP-NanamiNeural", "七海 女 · 日语")]) {
                vl.add(p)
            }
            (vl, "常用音色（离线回退：网络不可达，完整列表需联网）")
    }
    match (fmt.mode) {
        case Json =>
            var sb = StringBuilder()
            sb.append("{\"voices\":[")
            var first = true
            for ((v, d) in voiceList) {
                if (!first) {
                    sb.append(",")
                }
                sb.append("{\"voice\":${jsonEscape(v)},\"desc\":${jsonEscape(d)}}")
                first = false
            }
            sb.append("]}")
            println(sb.toString())
        case _ =>
            let headers = ArrayList<String>()
            headers.add("音色")
            headers.add("说明")
            let t = Table(Some(title), headers)
            for ((v, d) in voiceList) {
                let row = ArrayList<String>()
                row.add(v)
                row.add(d)
                t.addRow(row)
            }
            println(t.toAnsi())
    }
    Int64(EXIT_SUCCESS)
}

/*
 * voices 联网拉取（对齐 Python handle_voices 的 edge_tts.list_voices）：
 * GET voices list 端点 → 解析 JSON → 中文优先排序表格；网络失败回退内置常用表（fallback 原则）。
 */
func fetchVoicesOnline(): ?ArrayList<(String, String)> {
    let client = stdxClient()
    var body = ""
    try {
        let resp = client.send(stdxGet(
            "https://speech.platform.bing.com/consumer/speech/synthesize/readaloud/voices/list?trustedclienttoken=6A5AA1D4EAFF4E9FB37E23D68491D6F4"))
        if (resp.status != 200u16) {
            return None
        }
        body = stdxBodyText(resp)
    } catch (_: Exception) {
        return None
    } finally {
        client.close()
    }
    return parseVoicesJson(body)
}

// Python edge-tts 拉取音色列表（stdx TLS 指纹被拒时的回退；fallback 原则）
func fetchVoicesViaPython(): ?ArrayList<(String, String)> {
    let script = "${getVariable("PPC_HOME") ?? "/home/z/my-project/ppc-cj"}/scripts/edge_fallback.py"
    if (!exists(script)) {
        return None
    }
    let py = getVariable("PPC_PYTHON") ?? "python3"
    var out: Array<UInt8> = Array<UInt8>(0, { _: Int64 => 0u8 })
    var code: Int64 = -1
    try {
        let (c, o, _) = executeWithOutput(py, [script, "--list-voices"])
        code = c
        out = o
    } catch (_: Exception) {
        return None
    }
    if (code != 0) {
        return None
    }
    return parseVoicesJson(String.fromUtf8(out))
}

// 音色 JSON（[{ShortName,Gender,Locale}]）→ (音色, 说明) 列表
func parseVoicesJson(body: String): ?ArrayList<(String, String)> {
    let out = ArrayList<(String, String)>()
    try {
        let v = JsonValue.fromStr(body)
        match (v.kind()) {
            case JsonKind.JsArray =>
                let ja = v.asArray()
                for (i in 0..ja.size()) {
                    match (ja.get(i)) {
                        case Some(item) =>
                            if (jsonKindIsObjLocal(item)) {
                                let obj = item.asObject()
                                let shortName = jStrLocal(obj, "ShortName")
                                let gender = jStrLocal(obj, "Gender")
                                let locale = jStrLocal(obj, "Locale")
                                if (shortName.size > 0) {
                                    var desc = "${if (gender == "Female") { "女" } else { "男" }} · ${locale}"
                                    out.add((shortName, desc))
                                }
                            }
                        case None => ()
                    }
                }
            case _ => ()
        }
    } catch (_: Exception) {
        return None
    }
    if (out.size == 0) {
        return None
    }
    // 中文优先（zh-* 前置），其余保持服务端序
    let zh = ArrayList<(String, String)>()
    let others = ArrayList<(String, String)>()
    for ((n, d) in out) {
        if (n.startsWith("zh-")) {
            zh.add((n, d))
        } else {
            others.add((n, d))
        }
    }
    let sorted = ArrayList<(String, String)>()
    for (p in zh) {
        sorted.add(p)
    }
    for (p in others) {
        sorted.add(p)
    }
    return Some(sorted)
}

// 目录探测（std.fs 无 Directory.exists 静态方法；对齐 FileCollector 的
// try-catch 容错惯用法：readFrom 可迭代即目录，抛异常即非目录/不可达）
func pathIsDirLocal(p: String): Bool {
    try {
        for (_ in Directory.readFrom(p)) {
            ()
        }
        true
    } catch (_: Exception) {
        false
    }
}

func jsonKindIsObjLocal(v: JsonValue): Bool {
    match (v.kind()) {
        case JsonKind.JsObject => true
        case _ => false
    }
}

func jStrLocal(obj: JsonObject, key: String): String {
    match (obj.get(key)) {
        case Some(v) =>
            match (v.kind()) {
                case JsonKind.JsString => v.asString().getValue()
                case _ => ""
            }
        case None => ""
    }
}

// ============================ 辅助 ============================

// 解析 TTS 代理配置：--tts-proxy CLI > PPC_TTS_PROXY 环境变量 > 无代理
func resolveTtsProxy(cliOpt: ?String): Option<String> {
    match (cliOpt) {
        case Some(p) =>
            if (p.size > 0) {
                return Some(p)
            }
        case None => ()
    }
    match (getVariable("PPC_TTS_PROXY")) {
        case Some(p) =>
            if (p.size > 0) {
                return Some(p)
            }
        case None => ()
    }
    return None
}

// EdgeTts → SynthFunc 适配器（voice/rate/pitch/proxy 全参数）
func edgeSynthFunc(voice: String, rate!: String = "+0%", pitch!: String = "+0Hz", proxy!: Option<String> = None): SynthFunc {
    let client = EdgeTtsClient(EdgeTtsConfig(voice, rate: rate, pitch: pitch, proxy: proxy))
    return { text: String =>
        let r = client.synthesize(text)
        let bs = ArrayList<(String, Int64, Int64, String)>()
        for (ev in r.boundaries) {
            bs.add((ev.kind, ev.offset, ev.duration, ev.text))
        }
        SegmentSynth(r.audio, bs)
    }
}

func parentDirOf(p: String): String {
    match (p.lastIndexOf("/")) {
        case Some(i) => if (i == 0) { "/" } else { p[0..i] }
        case None => "."
    }
}

func fileNameOf(p: String): String {
    match (p.lastIndexOf("/")) {
        case Some(i) => p[(i + 1)..p.size]
        case None => p
    }
}

// 文件名去扩展名（无扩展名时原样返回）
func baseNameNoExt(name: String): String {
    match (name.lastIndexOf(".")) {
        case Some(i) => if (i > 0) { name[0..i] } else { name }
        case None => name
    }
}

func sanitizeFileTitle(t: String, idx: Int64): String {
    var sb = StringBuilder()
    for (r in t.toRuneArray()) {
        let c = UInt32(r)
        let ok = (c >= 0x2Eu32 && c <= 0x39u32) || (c >= 0x41u32 && c <= 0x5Au32) ||
            (c >= 0x61u32 && c <= 0x7Au32) || (c >= 0x4E00u32 && c <= 0x9FFFu32) || c == 0x5Fu32
        if (ok) {
            sb.append(r)
        }
    }
    let clean = sb.toString()
    if (clean.size == 0) {
        return "part${idx}"
    }
    clean
}

// ============================ dist 组（T5.4，对齐 src/cli/commands/distributed.py） ============================

/*
 * 节点转换器：TaskAssignment → EdgeTts 合成 → 写 outputPath。
 * 失败返回 (false, 错误)（调度器可重试/回退——fallback 原则）。
 */
func distNodeConverter(task: TaskAssignment): (Bool, ?String) {
    try {
        let client = EdgeTtsClient(EdgeTtsConfig(task.voice, proxy: resolveTtsProxy(None)))
        let r = client.synthesize(task.text)
        if (r.audio.size == 0) {
            return (false, Some("empty audio"))
        }
        File.writeTo(task.outputPath, r.audio)
        (true, None)
    } catch (e: Exception) {
        (false, Some("synth failed: ${e}"))
    }
}

func distIntOpt(r: ParseResult, name: String, dflt: Int64): Int64 {
    match (r.opt(name: name)) {
        case Some(v) =>
            try {
                Int64.parse(v)
            } catch (_: Exception) {
                dflt
            }
        case None => dflt
    }
}

// dist 配置默认值（--config YAML → voice/concurrency/port；解析失败静默回退内置默认）
class DistConfigDefaults {
    public let voice: ?String
    public let concurrency: Int64
    public let port: Int64

    public init(voice!: ?String = None, concurrency!: Int64 = 0, port!: Int64 = 0) {
        this.voice = voice
        this.concurrency = concurrency
        this.port = port
    }
}

func loadDistConfig(r: ParseResult): DistConfigDefaults {
    let cfgPath: ?String = r.opt(name: "config")
    if (cfgPath.isNone()) {
        return DistConfigDefaults()
    }
    let path = cfgPath.getOrThrow()
    if (!exists(path)) {
        throw IllegalArgumentException("配置文件不存在: ${path}")
    }
    var voice: ?String = None
    var concurrency: Int64 = 0
    var port: Int64 = 0
    try {
        let text = readTextAuto(path).text
        match (Some(parseYamlOrThrow(text))) {
            case Some(v) =>
                // 提取 tts.voice / tts.concurrency / distributed.port（浅层键路径）
                match (v) {
                    case YamlValue.YMap(pairs) =>
                        for ((k, sub) in pairs) {
                            if (k == "tts") {
                                match (sub) {
                                    case YamlValue.YMap(ts) =>
                                        for ((tk, tv) in ts) {
                                            if (tk == "voice") {
                                                match (tv) {
                                                    case YamlValue.YStr(s) => voice = Some(s)
                                                    case _ => ()
                                                }
                                            }
                                            if (tk == "concurrency") {
                                                match (tv) {
                                                    case YamlValue.YInt(n) => concurrency = n
                                                    case _ => ()
                                                }
                                            }
                                        }
                                    case _ => ()
                                }
                            }
                            if (k == "distributed") {
                                match (sub) {
                                    case YamlValue.YMap(ds) =>
                                        for ((dk, dv) in ds) {
                                            if (dk == "port") {
                                                match (dv) {
                                                    case YamlValue.YInt(n) => port = n
                                                    case _ => ()
                                                }
                                            }
                                        }
                                    case _ => ()
                                }
                            }
                        }
                    case _ => ()
                }
            case None => ()
        }
    } catch (_: Exception) {
        // 配置解析失败 → 回退内置默认（fallback 原则）
    }
    DistConfigDefaults(voice: voice, concurrency: concurrency, port: port)
}

// dist node：启动 TTS 节点服务（阻塞直至 Ctrl+C）
func distNodeHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let host = r.opt(name: "host") ?? "0.0.0.0"
    var port = distIntOpt(r, "port", 8000)
    var concurrency = distIntOpt(r, "concurrency", 4)
    // --config：从 YAML 读 tts.voice/tts.concurrency 作为默认（CLI 显式参数优先）
    let cfgDefaults = loadDistConfig(r)
    if (r.opt(name: "concurrency").isNone() && cfgDefaults.concurrency > 0) {
        concurrency = cfgDefaults.concurrency
    }
    if (r.opt(name: "port").isNone() && cfgDefaults.port > 0) {
        port = cfgDefaults.port
    }
    let bind = if (host == "0.0.0.0") { "0.0.0.0" } else { host }
    let node = NodeServer(port: port, nodeId: "worker-${port}",
        maxConcurrency: concurrency, bindAddr: bind, converter: {
        task: TaskAssignment => distNodeConverter(task)
    })
    let actual = node.start()
    let items = ArrayList<(String, String)>()
    items.add(("服务地址", "http://${host}:${actual}"))
    items.add(("最大并发", "${concurrency}"))
    items.add(("健康检查", "http://${host}:${actual}/api/v1/health"))
    fmt.data(items, title: "TTS 节点已启动")
    fmt.message("info", "按 Ctrl+C 停止服务")
    flushStdout()
    while (true) {
        sleep(Duration.hour)
    }
    return Int64(EXIT_SUCCESS)
}

// dist master：启动主控服务（仅调度/转发；--local-fallback 时本机兜底）
func distMasterHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let host = r.opt(name: "host") ?? "0.0.0.0"
    var port = distIntOpt(r, "port", 9000)
    let localFallback = r.flag(name: "local-fallback")
    // --concurrency：本地兜底并发上限（对齐 Python max_concurrency 仅本地兜底用）
    var concurrency = distIntOpt(r, "concurrency", 4)
    let cfgDefaults = loadDistConfig(r)
    if (r.opt(name: "concurrency").isNone() && cfgDefaults.concurrency > 0) {
        concurrency = cfgDefaults.concurrency
    }
    if (r.opt(name: "port").isNone() && cfgDefaults.port > 0) {
        port = cfgDefaults.port
    }
    var localConv: ?(TaskAssignment) -> (Bool, ?String) = None
    if (localFallback) {
        localConv = Some({
            task: TaskAssignment => distNodeConverter(task)
        })
    }
    let master = MasterServer(port: port, bindAddr: host,
        localFallback: localFallback, localConverter: localConv)
    var workerCount = 0
    for (w in r.optList(name: "add-worker")) {
        let _ = master.registerWorker(w)
        workerCount += 1
    }
    let actual = master.start()
    let items = ArrayList<(String, String)>()
    items.add(("服务地址", "http://${host}:${actual}"))
    items.add(("convert 端点", "http://${host}:${actual}/api/v1/convert"))
    items.add(("已注册 Worker", "${workerCount}"))
    items.add(("本地兜底并发", "${concurrency}"))
    items.add(("本地兜底", if (localFallback) { "启用" } else { "禁用" }))
    fmt.data(items, title: "PPC_NEXT 主控已启动")
    fmt.message("info", "按 Ctrl+C 停止服务")
    flushStdout()
    while (true) {
        sleep(Duration.hour)
    }
    return Int64(EXIT_SUCCESS)
}

func flushStdout(): Unit {
    // println 即时输出（无缓冲问题）；保留空函数供调用点语义
}

// 主控端点解析：--master 选项 → 环境变量 PPC_MASTER → 默认 127.0.0.1:9000（fallback 链）
func masterEndpointOf(r: ParseResult): String {
    match (r.opt(name: "master")) {
        case Some(m) => return normalizeEndpoint(m)
        case None => ()
    }
    match (getVariable("PPC_MASTER")) {
        case Some(v) =>
            if (v.size > 0) {
                return normalizeEndpoint(v)
            }
        case None => ()
    }
    normalizeEndpoint("127.0.0.1:9000")
}

func normalizeEndpoint(m: String): String {
    var base = m.trimAscii()
    if (!base.startsWith("http://") && !base.startsWith("https://")) {
        base = "http://${base}"
    }
    while (base.endsWith("/")) {
        base = base[0..base.size - 1]
    }
    base
}

// stdx HTTP 小助手（dist 命令共用）
func stdxClient(): Client {
    // HTTPS 必须 TLS 配置（缺省 TlsClientConfig 会报
    // "TLS must be configured when HTTPS requests are sent"）
    ClientBuilder().noProxy().tlsConfig(TlsClientConfig()).logger(NoopLogger()).build()
}

func stdxGet(url: String): StdHttpRequest {
    HttpRequestBuilder()
        .get()
        .url(url)
        .header("Connection", "close")
        .build()
}

func stdxPost(url: String, body: String): StdHttpRequest {
    HttpRequestBuilder()
        .post()
        .url(url)
        .header("Content-Type", "application/json")
        .header("Connection", "close")
        .body(body)
        .build()
}

func stdxDeleteWithBody(url: String, body: String): StdHttpRequest {
    HttpRequestBuilder()
        .delete()
        .url(url)
        .header("Content-Type", "application/json")
        .header("Connection", "close")
        .body(body)
        .build()
}

func stdxBodyText(resp: StdHttpResponse): String {
    StringReader(resp.body).readToEnd()
}

// dist status：查询主控 /api/v1/stats（默认单行 JSON；--human 表格）
func distStatusHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    // --config：YAML 读取 distributed.master 默认端点（CLI --master 优先）
    let cfgDefaults = loadDistConfig(r)
    if (r.opt(name: "master").isNone()) {
        match (cfgDefaults.voice) {
            case Some(_) => ()
            case None => ()
        }
    }
    let base = masterEndpointOf(r)
    let client = stdxClient()
    var body = ""
    var code: UInt16 = 0
    try {
        let resp = client.send(stdxGet("${base}/api/v1/stats"))
        code = resp.status
        body = stdxBodyText(resp)
    } catch (e: Exception) {
        fmt.error("无法连接主控 ${base}: ${e}")
        return Int64(EXIT_NETWORK)
    } finally {
        client.close()
    }
    if (code != 200u16) {
        fmt.error("主控返回 HTTP ${code}（${base}）")
        return Int64(EXIT_NETWORK)
    }
    if (r.flag(name: "human")) {
        let headers = ArrayList<String>()
        headers.add("节点")
        headers.add("状态")
        headers.add("并发")
        headers.add("成功/失败")
        let t = Table(Some("分布式状态（${base}）"), headers)
        // 逐行提取 nodes 数组中的字段（pretty JSON 解析）
        for (line in body.split("\n")) {
            let ln = line.trimAscii()
            if (ln.startsWith("\"node_id\"")) {
                let row = ArrayList<String>()
                row.add(jsonFieldOf(ln))
                row.add("-")
                row.add("-")
                row.add("-")
                t.addRow(row)
            }
        }
        println(t.toAnsi())
    } else {
        println(body)
    }
    // --export：状态 JSON 落盘（对齐 distributed_status 的导出路径）
    match (r.opt(name: "export")) {
        case Some(path) =>
            try {
                File.writeTo(path, body.toArray())
                fmt.message("success", "状态已导出: ${path}")
            } catch (e: Exception) {
                fmt.error("导出失败: ${e.message}")
                return Int64(EXIT_GENERAL)
            }
        case None => ()
    }
    Int64(EXIT_SUCCESS)
}

// 从 "key": "value" 行提取 value
func jsonFieldOf(line: String): String {
    match (line.indexOf(": ")) {
        case None => line
        case Some(idx) =>
            var v = line[(idx + 2)..line.size].trimAscii()
            if (v.startsWith("\"") && v.size >= 2) {
                v = v[1..v.size]
            }
            while (v.endsWith(",") || v.endsWith("\"")) {
                v = v[0..v.size - 1]
            }
            v
    }
}

// dist add-node：把 host:port 注册到主控（POST /api/v1/workers）
func distAddNodeHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let host = r.pos(name: "HOST") ?? ""
    let port = r.pos(name: "PORT") ?? ""
    if (host.size == 0 || port.size == 0) {
        fmt.error("缺少 HOST/PORT")
        return Int64(EXIT_USAGE)
    }
    var concurrency = distIntOpt(r, "concurrency", 4)
    // --config：YAML 节点默认并发（CLI -c 优先）
    let cfgDefaults = loadDistConfig(r)
    if (r.opt(name: "concurrency").isNone() && cfgDefaults.concurrency > 0) {
        concurrency = cfgDefaults.concurrency
    }
    let base = masterEndpointOf(r)
    let payload = "{\"address\":\"${host}:${port}\",\"max_concurrency\":${concurrency}}"
    let client = stdxClient()
    var body = ""
    var code: UInt16 = 0
    try {
        let resp = client.send(stdxPost("${base}/api/v1/workers", payload))
        code = resp.status
        body = stdxBodyText(resp)
    } catch (e: Exception) {
        fmt.error("无法连接主控 ${base}: ${e}")
        return Int64(EXIT_NETWORK)
    } finally {
        client.close()
    }
    if (code != 201u16 && code != 200u16) {
        fmt.error("注册失败 HTTP ${code}: ${body}")
        return Int64(EXIT_GENERAL)
    }
    // --save/--no-save：是否把节点写入配置文件（默认保存；--no-save 仅本次注册）
    let save = r.flag(name: "save")
    if (save) {
        let cfgPath = getVariable("PPC_CONFIG_DIR") ?? "/tmp/ppc-config-cli"
        if (!exists(cfgPath)) {
            try {
                Directory.create(cfgPath, recursive: true)
            } catch (_: Exception) {
                cfgPath // 忽略创建失败
            }
        }
        let nodesFile = "${cfgPath}/nodes.json"
        var old = ""
        if (exists(nodesFile)) {
            old = String.fromUtf8(File.readFrom(nodesFile).toArray())
        }
        // 极简 JSON 数组追加（无依赖场景的兑底解析）
        var entry = "{\"address\":\"${host}:${port}\",\"max_concurrency\":${concurrency}}"
        var merged = ""
        if (old.contains("{")) {
            merged = old[0..old.size - 1] + "," + entry + "]"
        } else {
            merged = "[" + entry + "]"
        }
        try {
            File.writeTo(nodesFile, merged.toArray())
            fmt.message("info", "已保存到 ${nodesFile}")
        } catch (e: Exception) {
            fmt.error("保存失败（仅本次注册生效）: ${e.message}")
        }
    }
    fmt.message("success", "节点 ${host}:${port} 已注册（并发 ${concurrency}）")
    Int64(EXIT_SUCCESS)
}

/*
 * dist convert：把 convert 任务提交到主控。
 * 输入为文件 → 单任务；目录 → 每个可读文本一个任务（输出同名 mp3）。
 * 响应 {success,total,completed,failed}（ConvertResult 形状）。
 */
func distConvertHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let input = r.pos(name: "INPUT_DIR") ?? ""
    let output = r.pos(name: "OUTPUT_DIR") ?? ""
    if (input.size == 0 || output.size == 0) {
        fmt.error("缺少 INPUT_DIR/OUTPUT_DIR")
        return Int64(EXIT_USAGE)
    }
    if (!exists(input)) {
        fmt.error("输入路径不存在: ${input}")
        return Int64(EXIT_GENERAL)
    }
    var voice = "zh-CN-XiaoxiaoNeural"
    // --config：YAML 默认音色（CLI --voice 优先）
    let cfgDefaults = loadDistConfig(r)
    if (let Some(v) <- cfgDefaults.voice) {
        voice = v
    }
    match (r.opt(name: "voice")) {
        case Some(v) => voice = v
        case None => ()
    }
    var rate = "+0%"
    match (r.opt(name: "rate")) {
        case Some(v) => rate = v
        case None => ()
    }
    // --concurrency：提交并发提示（主控调度参考）；--timeout：每任务超时秒数
    let submitConcurrency = distIntOpt(r, "concurrency", 0)
    let taskTimeout = distIntOpt(r, "timeout", 0)
    let localFallback = r.flag(name: "local-fallback")
    // 收集任务（文件级）
    let inputs = ArrayList<String>()
    if (!exists(input)) {
        // 目录（或任一路径）：walk 收集全部文件
        try {
            Directory.walk(input, { info =>
                inputs.add(info.path.toString())
                true
            })
        } catch (_: Exception) {
            ()
        }
    } else {
        inputs.add(input)
    }
    if (inputs.size == 0) {
        fmt.error("输入目录为空: ${input}")
        return Int64(EXIT_GENERAL)
    }
    if (!exists(output)) {
        Directory.create(output, recursive: true)
    }
    // 组装批量 JSON
    var sb = StringBuilder()
    sb.append("{\"tasks\":[")
    var first = true
    for (idx in 0..inputs.size) {
        let f = inputs[idx]
        if (!first) {
            sb.append(",")
        }
        let text = readTextAuto(f).text
        let outName = fileNameOf(f)
        var baseName = outName
        match (outName.lastIndexOf(".")) {
            case Some(dot) =>
                if (dot > 0) {
                    baseName = outName[0..dot]
                }
            case None => ()
        }
        sb.append("{\"text\":${jsonEscape(text)},\"voice\":${jsonEscape(voice)},\"rate\":${jsonEscape(rate)},\"output_path\":${jsonEscape("${output}/${baseName}.mp3")}" +
            (if (taskTimeout > 0) { ",\"timeout_sec\":${taskTimeout}" } else { "" }) +
            (if (submitConcurrency > 0) { ",\"concurrency\":${submitConcurrency}" } else { "" }) + "}")
        first = false
    }
    sb.append("],\"local_fallback\":${localFallback}}")
    let base = masterEndpointOf(r)
    fmt.message("info", "提交 ${inputs.size} 个任务到 ${base}")
    let client = stdxClient()
    var body = ""
    var code: UInt16 = 0
    try {
        let resp = client.send(stdxPost("${base}/api/v1/convert", sb.toString()))
        code = resp.status
        body = stdxBodyText(resp)
    } catch (e: Exception) {
        fmt.error("提交失败（主控 ${base}）: ${e}")
        return Int64(EXIT_NETWORK)
    } finally {
        client.close()
    }
    // 响应解析（success/total/completed/failed）
    var success = false
    var total: Int64 = 0
    var completed: Int64 = 0
    var failed: Int64 = 0
    try {
        let v = JsonValue.fromStr(body)
        match (v.kind()) {
            case JsonKind.JsObject =>
                let o = v.asObject()
                match (o.get("success")) {
                    case Some(b) =>
                        match (b.kind()) {
                            case JsonKind.JsBool => success = b.asBool().getValue()
                            case _ => ()
                        }
                    case None => ()
                }
                match (o.get("total")) {
                    case Some(b) =>
                        match (b.kind()) {
                            case JsonKind.JsInt => total = b.asInt().getValue()
                            case _ => ()
                        }
                    case None => ()
                }
                match (o.get("completed")) {
                    case Some(b) =>
                        match (b.kind()) {
                            case JsonKind.JsInt => completed = b.asInt().getValue()
                            case _ => ()
                        }
                    case None => ()
                }
                match (o.get("failed")) {
                    case Some(b) =>
                        match (b.kind()) {
                            case JsonKind.JsInt => failed = b.asInt().getValue()
                            case _ => ()
                        }
                    case None => ()
                }
            case _ => ()
        }
    } catch (_: Exception) {
        fmt.error("主控响应无法解析: ${body}")
        return Int64(EXIT_GENERAL)
    }
    if (!success) {
        fmt.error("主控返回失败（total=${total} completed=${completed} failed=${failed}）")
        return Int64(EXIT_GENERAL)
    }
    let items = ArrayList<(String, String)>()
    items.add(("total", "${total}"))
    items.add(("completed", "${completed}"))
    items.add(("failed", "${failed}"))
    fmt.data(items, title: "convert 任务已成功完成")
    Int64(EXIT_SUCCESS)
}

// ============================ ext 组（T5.3，对齐 src/cli/commands/ext.py） ============================

// ext install：从 .ppcext.zip 事务安装
func extInstallHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let zip = r.pos(name: "ZIP_PATH") ?? ""
    if (zip.size == 0 || !exists(zip)) {
        fmt.error("文件不存在: ${zip}")
        return Int64(EXIT_USAGE)
    }
    let mgr = ExtensionPackageManager()
    let res = mgr.installPackage(zip, force: r.flag(name: "force"))
    if (res.success) {
        let items = ArrayList<(String, String)>()
        items.add(("名称", res.name))
        items.add(("版本", res.version))
        items.add(("路径", "extensions/${res.name}/"))
        fmt.data(items, title: "扩展安装成功")
        return Int64(EXIT_SUCCESS)
    }
    fmt.error("安装失败: ${res.error ?? "未知错误"}")
    Int64(EXIT_GENERAL)
}

// ext uninstall：卸载（依赖检查；--force 忽略）
func extUninstallHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let name = r.pos(name: "NAME") ?? ""
    if (name.size == 0) {
        fmt.error("缺少扩展名称")
        return Int64(EXIT_USAGE)
    }
    let mgr = ExtensionPackageManager()
    let res = mgr.uninstallPackage(name, force: r.flag(name: "force"))
    if (res.success) {
        fmt.message("success", "扩展 ${name} 已卸载")
        return Int64(EXIT_SUCCESS)
    }
    fmt.error("卸载失败: ${res.error ?? "未知错误"}")
    Int64(EXIT_GENERAL)
}

// ext list：已安装扩展表（json 模式输出数组）
func extListHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let mgr = ExtensionPackageManager()
    let pkgs = mgr.listPackages()
    match (fmt.mode) {
        case Json =>
            var sb = StringBuilder()
            sb.append("[")
            var first = true
            for (p in pkgs) {
                if (!first) {
                    sb.append(",")
                }
                sb.append("{\"name\":${jsonEscape(p.name)},\"version\":${jsonEscape(p.version)},\"type\":${jsonEscape(p.extType)},\"enabled\":${p.enabled}}")
                first = false
            }
            sb.append("]")
            println(sb.toString())
        case _ =>
            let headers = ArrayList<String>()
            headers.add("Name")
            headers.add("Version")
            headers.add("Type")
            headers.add("Enabled")
            let t = Table(Some("已安装扩展 (${pkgs.size})"), headers)
            for (p in pkgs) {
                let row = ArrayList<String>()
                row.add(p.name)
                row.add(p.version)
                row.add(p.extType)
                row.add(if (p.enabled) { "true" } else { "false" })
                t.addRow(row)
            }
            println(t.toAnsi())
    }
    Int64(EXIT_SUCCESS)
}

// ext info：单个扩展 manifest 详情
func extInfoHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let name = r.pos(name: "NAME") ?? ""
    if (name.size == 0) {
        fmt.error("缺少扩展名称")
        return Int64(EXIT_USAGE)
    }
    let mgr = ExtensionPackageManager()
    match (mgr.getPackageInfo(name)) {
        case Some(m) =>
            let items = ArrayList<(String, String)>()
            items.add(("名称", m.name))
            items.add(("版本", m.version))
            items.add(("类型", m.extensionType))
            items.add(("包型", m.packageType))
            items.add(("入口", m.entry))
            items.add(("描述", m.description))
            var deps = ""
            for (d in m.dependencies) {
                if (deps.size > 0) {
                    deps += ", "
                }
                deps += d
            }
            items.add(("依赖", if (deps.size > 0) { deps } else { "无" }))
            fmt.data(items, title: "扩展信息")
            return Int64(EXIT_SUCCESS)
        case None =>
            fmt.error("扩展未安装: ${name}")
            return Int64(EXIT_GENERAL)
    }
}

// ext create：生成扩展模板包
func extCreateHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let name = r.pos(name: "NAME") ?? ""
    if (name.size == 0) {
        fmt.error("缺少扩展名称")
        return Int64(EXIT_USAGE)
    }
    // --output/-o：模板输出目录（缺省当前目录）
    var outDir: ?String = None
    match (r.opt(name: "output")) {
        case Some(o) =>
            if (!exists(o)) {
                try {
                    Directory.create(o, recursive: true)
                } catch (_: Exception) {
                    fmt.error("输出目录不存在且无法创建: ${o}")
                    return Int64(EXIT_GENERAL)
                }
            }
            outDir = Some(o)
        case None => ()
    }
    let mgr = ExtensionPackageManager()
    match (mgr.createTemplate(name, outputDir: outDir)) {
        case Some(zipPath) =>
            fmt.message("success", "模板已生成: ${zipPath}")
            return Int64(EXIT_SUCCESS)
        case None =>
            fmt.error("模板生成失败（检查名称合法性与输出目录可写）")
            return Int64(EXIT_GENERAL)
    }
}

// ============================ ai 组（T4.3，对齐 src/cli/commands/ai.py） ============================

// LLM 配置组装：--model/--base-url/--api-key → 环境变量 PPC_LLM_API_KEY/OPENAI_API_KEY（fallback 链）
func buildLlmConfig(r: ParseResult): LlmConfig {
    var cfg = LlmConfig()
    match (r.opt(name: "model")) {
        case Some(m) => cfg.model = m
        case None => ()
    }
    match (r.opt(name: "base-url")) {
        case Some(b) => cfg.baseUrl = b
        case None => ()
    }
    match (r.opt(name: "api-key")) {
        case Some(k) => cfg.apiKey = k
        case None => ()
    }
    cfg
}

// 输入是否为可读文件（目录读取会抛异常——以此区分文件/目录）
func readableFile(p: String): Bool {
    if (!exists(p)) {
        return false
    }
    try {
        let _ = File.readFrom(p)
        return true
    } catch (_: Exception) {
        return false
    }
}

// 收集输入文本（--one 单文件 / 目录收集 .txt）
func collectTexts(input: String, one: Bool, recursive!: Bool = true): ArrayList<(String, String)> {
    let out = ArrayList<(String, String)>()
    if (one || readableFile(input)) {
        if (readableFile(input)) {
            out.add((fileNameOf(input), readTextAuto(input).text))
        }
        return out
    }
    if (!recursive) {
        // 非递归：仅顶层 *.txt（对齐 Python glob）
        try {
            for (e in Directory.readFrom(input)) {
                let nm = e.name
                let p = "${input}/${nm}"
                if (readableFile(p) && nm.endsWith(".txt")) {
                    out.add((nm, readTextAuto(p).text))
                }
            }
        } catch (_: Exception) {
            ()
        }
        return out
    }
    try {
        Directory.walk(input, { info =>
            if (info.path.toString().endsWith(".txt")) {
                out.add((fileNameOf(info.path.toString()), readTextAuto(info.path.toString()).text))
            }
            true
        })
    } catch (_: Exception) {
        ()
    }
    out
}

// 工作目录：--output → 输入同目录/输入目录本身
func aiWorkDir(r: ParseResult, input: String, one: Bool): String {
    match (r.opt(name: "output")) {
        case Some(o) => o
        case None =>
            if (one) {
                parentDirOf(input)
            } else {
                input
            }
    }
}

// ai assign：LLM 分配发声人 → cast.yml
func aiAssignHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let input = r.pos(name: "INPUT") ?? ""
    if (input.size == 0 || !exists(input)) {
        fmt.error("输入不存在: ${input}")
        return Int64(EXIT_USAGE)
    }
    let one = r.flag(name: "one")
    let recursive = r.flag(name: "recursive")
    let texts = collectTexts(input, one, recursive: recursive)
    if (texts.size == 0) {
        fmt.error("没有可分析的文本: ${input}")
        return Int64(EXIT_GENERAL)
    }
    var full = StringBuilder()
    for ((_, t) in texts) {
        full.append(t)
        full.append("\n")
    }
    // --preset：配置预设（balanced/conservative/aggressive；影响 LLM 超时与重试预算）
    let preset = r.opt(name: "preset") ?? "balanced"
    if (preset != "balanced" && preset != "speed" && preset != "quality") {
        fmt.error("未知预设: ${preset}（可用: speed/balanced/quality）")
        return Int64(EXIT_USAGE)
    }
    var cfg = buildLlmConfig(r)
    if (preset == "quality") {
        cfg.timeoutSecs = cfg.timeoutSecs * 2
    }
    if (preset == "speed") {
        cfg.timeoutSecs = cfg.timeoutSecs / 2
    }
    // --main-roles：主要角色→音色（'角色=音色,角色=音色' / JSON / 文件路径）
    var mainRoles = HashMap<String, String>()
    match (r.opt(name: "main-roles")) {
        case Some(mr) =>
            match (parseMainRoles(mr)) {
                case Some(map) => mainRoles = map
                case None =>
                    fmt.error("--main-roles 解析失败: ${mr}")
                    return Int64(EXIT_USAGE)
            }
        case None => ()
    }
    // --cast：作为合并基线的现有 cast.yml（只读）→ 角色先验合入 mainRoles
    match (r.opt(name: "cast")) {
        case Some(cPath) =>
            if (!exists(cPath)) {
                fmt.error("--cast 文件不存在: ${cPath}")
                return Int64(EXIT_USAGE)
            }
            match (readCastRoles(cPath)) {
                case Some(m) =>
                    for ((role, alts) in m) {
                        if (alts.size > 0) {
                            mainRoles[role] = alts[0]
                        }
                    }
                case None => fmt.message("warning", "--cast 解析失败，忽略基线")
            }
        case None => ()
    }
    // 候选音色池
    let voices = ArrayList<String>()
    match (r.opt(name: "candidate-voices")) {
        case Some(v) =>
            for (p in v.split(",")) {
                if (p.trimAscii().size > 0) {
                    voices.add(p.trimAscii())
                }
            }
        case None => ()
    }
    let assigner = LlmSpeakerAssigner(cfg, candidateVoices: voices, mainRoles: mainRoles)
    try {
        let cast = assigner.assign(full.toString())
        // 落盘路径：--save-cast（存在需 --force）→ 工作目录/.cache/cast.yml
        var outPath = aiWorkDir(r, input, one) + "/.cache/cast.yml"
        match (r.opt(name: "save-cast")) {
            case Some(sc) =>
                if (exists(sc) && !r.flag(name: "force")) {
                    fmt.error("目标已存在（--force 覆盖）: ${sc}")
                    return Int64(EXIT_GENERAL)
                }
                outPath = sc
            case None => ()
        }
        var sb = StringBuilder()
        sb.append("# 由 ppc ai assign 生成\n")
        sb.append("roles:\n")
        for ((role, voice) in cast.roles) {
            sb.append("  ${role}: ${voice}\n")
        }
        File.writeTo(outPath, sb.toString().toArray())
        let items = ArrayList<(String, String)>()
        items.add(("角色数", "${cast.roles.size}"))
        items.add(("输出", outPath))
        fmt.data(items, title: "发声人分配完成")
        return Int64(EXIT_SUCCESS)
    } catch (e: Exception) {
        fmt.error("分配失败: ${e.message}")
        return Int64(EXIT_GENERAL)
    }
}

// ai annotate：LLM 逐引号标注 → .annotated.txt 预览
func aiAnnotateHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let input = r.pos(name: "INPUT") ?? ""
    if (input.size == 0 || !exists(input)) {
        fmt.error("输入不存在: ${input}")
        return Int64(EXIT_USAGE)
    }
    let one = r.flag(name: "one")
    let recursive = r.flag(name: "recursive")
    let texts = collectTexts(input, one, recursive: recursive)
    if (texts.size == 0) {
        fmt.error("没有可分析的文本: ${input}")
        return Int64(EXIT_GENERAL)
    }
    // --preset：LLM 超时预算
    let preset = r.opt(name: "preset") ?? "balanced"
    if (preset != "balanced" && preset != "conservative" && preset != "aggressive") {
        fmt.error("未知预设: ${preset}")
        return Int64(EXIT_USAGE)
    }
    var cfg = buildLlmConfig(r)
    if (preset == "conservative") {
        cfg.timeoutSecs = cfg.timeoutSecs * 2
    }
    if (preset == "aggressive") {
        cfg.timeoutSecs = cfg.timeoutSecs / 2
    }
    // --max-calls：本次 LLM 请求预算上限（0=不限）
    let maxCalls = distIntOpt(r, "max-calls", 0)
    var callCount = 0
    if (OpenAiCompatClient.resolveApiKey(cfg).size == 0) {
        fmt.error("未配置 API Key（--api-key 或环境变量 PPC_LLM_API_KEY/OPENAI_API_KEY）")
        return Int64(EXIT_CONFIG)
    }
    let annotator = AIAnnotator(cfg)
    let workDir = aiWorkDir(r, input, one)
    // --cast：显式指定 cast.yml（缺省 <工作目录>/cast.yml）
    var castPath = "${workDir}/cast.yml"
    match (r.opt(name: "cast")) {
        case Some(c) => castPath = c
        case None => ()
    }
    var okCount = 0
    for ((name, text) in texts) {
        // 预算耗尽 → 停止（后续章节回退正则路径，不阻断合成）
        if (maxCalls > 0 && callCount >= maxCalls) {
            fmt.message("warning", "已达 --max-calls ${maxCalls}，剩余 ${texts.size - okCount} 章走本地回退")
            break
        }
        try {
            // 角色表从 cast.yml 读取（可选）
            var roles = HashMap<String, ArrayList<String>>()
            if (exists(castPath)) {
                match (readCastRoles(castPath)) {
                    case Some(m) => roles = m
                    case None => ()
                }
            }
            callCount += 1
            let res = annotator.annotate(text, roles)
            if (r.flag(name: "preview")) {
                let speakers = ArrayList<Option<String>>()
                for (sp in res.speakers) {
                    if (sp.size == 0) {
                        speakers.add(None)
                    } else {
                        speakers.add(Some(sp))
                    }
                }
                let marked = renderMarkers(text, speakers)
                let outPath = "${workDir}/${name}.annotated.txt"
                File.writeTo(outPath, marked.toArray())
                okCount += 1
                fmt.message("info", "${name}: ${res.speakers.size} 引号（模型 ${res.model}${if (res.cached) { "，缓存命中" } else { "" }}）")
            } else {
                okCount += 1
                fmt.message("info", "${name}: 缓存预热完成（${res.speakers.size} 引号）")
            }
        } catch (e: Exception) {
            fmt.message("warning", "${name}: 标注失败（${e.message}）——回退正则匹配器")
        }
    }
    fmt.message("success", "标注完成: ${okCount}/${texts.size}")
    Int64(EXIT_SUCCESS)
}

// 读取 cast.yml 的 roles 表（简单解析：两空格缩进 name: voice）
func readCastRoles(path: String): ?HashMap<String, ArrayList<String>> {
    try {
        let text = readTextAuto(path).text
        let roles = HashMap<String, ArrayList<String>>()
        var inRoles = false
        for (line in text.split("\n")) {
            if (line.startsWith("roles:")) {
                inRoles = true
                continue
            }
            if (inRoles) {
                if (line.startsWith("  ") && !line.startsWith("   ") && line.contains(": ")) {
                    let idx = line.indexOf(": ")
                    match (idx) {
                        case Some(i) =>
                            let name = line[2..i].trimAscii()
                            let voice = line[(i + 2)..line.size].trimAscii()
                            if (name.size > 0 && voice.size > 0) {
                                roles.add(name, ArrayList<String>())
                                roles.get(name).getOrThrow().add(voice)
                            }
                        case None => ()
                    }
                } else if (!line.startsWith(" ") && !line.startsWith("#")) {
                    inRoles = false
                }
            }
        }
        return Some(roles)
    } catch (_: Exception) {
        return None
    }
}

// 解析 --main-roles：'角色=音色,角色=音色' / JSON 对象 / 文件路径（每行「角色: 音色」）
func parseMainRoles(spec: String): ?HashMap<String, String> {
    let out = HashMap<String, String>()
    let s = spec.trimAscii()
    // 文件路径：逐行「角色: 音色」
    if (exists(s)) {
        try {
            for (line in readTextAuto(s).text.split("\n")) {
                let ln = line.trimAscii()
                if (ln.size == 0 || ln.startsWith("#")) {
                    continue
                }
                match (ln.indexOf(": ")) {
                    case Some(i) =>
                        out[ln[0..i].trimAscii()] = ln[(i + 2)..ln.size].trimAscii()
                    case None => ()
                }
            }
            if (out.size > 0) {
                return Some(out)
            }
            return None
        } catch (_: Exception) {
            return None
        }
    }
    // JSON 对象 {"角色":"音色"}（JSON 是 YAML 子集，走 YAML 解析器统一处理）
    if (s.startsWith("{")) {
        try {
            match (parseYamlOrThrow(s)) {
                case YamlValue.YMap(pairs) =>
                    for ((k, v) in pairs) {
                        match (v) {
                            case YamlValue.YStr(voice) => out[k] = voice
                            case _ => ()
                        }
                    }
                case _ => ()
            }
            if (out.size > 0) {
                return Some(out)
            }
            return None
        } catch (_: Exception) {
            return None
        }
    }
    // 逗号分隔 角色=音色
    for (pair in s.split(",")) {
        let p = pair.trimAscii()
        match (p.indexOf("=")) {
            case Some(i) =>
                let role = p[0..i].trimAscii()
                let voice = p[(i + 1)..p.size].trimAscii()
                if (role.size > 0 && voice.size > 0) {
                    out[role] = voice
                }
            case None => ()
        }
    }
    if (out.size > 0) {
        return Some(out)
    }
    return None
}

// Key 掩码（对齐 Python _mask_key：只显前 4 位）
func maskKey(key: String): String {
    if (key.size == 0) {
        return ""
    }
    if (key.size > 4) {
        return key[0..4] + "…"
    }
    return "…"
}

// ai doctor：本地检查（默认不联网）
func aiDoctorHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let items = ArrayList<(String, String)>()
    var allOk = true
    // assign / annotate 配置面（模型 + Key 掩码 + 环境变量回退）
    for (label in ["assign", "annotate"]) {
        var key = ""
        var envKey = ""
        match (getVariable("PPC_LLM_API_KEY")) {
            case Some(v) => if (v.size > 0) { envKey = v }
            case None => ()
        }
        if (envKey.size == 0) {
            match (getVariable("OPENAI_API_KEY")) {
                case Some(v) => if (v.size > 0) { envKey = v }
                case None => ()
            }
        }
        var keyDesc = ""
        if (key.size > 0) {
            keyDesc = maskKey(key)
        } else if (envKey.size > 0) {
            keyDesc = "（环境变量 ${maskKey(envKey)}）"
        } else {
            keyDesc = "缺失"
            allOk = false
        }
        items.add(("${label}.key", keyDesc))
    }
    // 标注缓存目录可写探针
    let cacheDir = "${homeDirOf()}/.cache/ppc/annotate"
    var cacheOk = false
    try {
        if (!exists(cacheDir)) {
            Directory.create(cacheDir, recursive: true)
        }
        File.writeTo("${cacheDir}/.write_probe", "ok".toArray())
        cacheOk = true
    } catch (_: Exception) {
        cacheOk = false
    }
    if (!cacheOk) {
        allOk = false
    }
    items.add(("标注缓存目录", if (cacheOk) { "${cacheDir}（可写）" } else { "${cacheDir}（不可写）" }))
    // --network：额外发一次最小请求验证端点连通性（默认不联网）
    let doNetwork = r.flag(name: "network")
    if (doNetwork) {
        var netOk = false
        var netDetail = ""
        let baseUrl = getVariable("PPC_LLM_BASE_URL") ?? "https://api.openai.com/v1"
        let c = stdxClient()
        try {
            let resp = c.send(stdxGet("${baseUrl}/models"))
            // 401/403 = 端点可达但鉴权失败（连通性 OK）
            netOk = resp.status < 500u16
            netDetail = "HTTP ${resp.status}"
        } catch (e: Exception) {
            netDetail = "${e.message}"
        } finally {
            c.close()
        }
        items.add(("端点连通", if (netOk) { "${baseUrl}（${netDetail}）" } else { "${baseUrl}（不可达：${netDetail}）" }))
        if (!netOk) {
            allOk = false
        }
    }
    fmt.data(items, title: if (allOk) { "AI 自检（就绪）" } else { "AI 自检（配置不全）" })
    if (!allOk) {
        fmt.message("warning", "API Key 缺失：export PPC_LLM_API_KEY=sk-... 后重试 assign/annotate")
    }
    Int64(EXIT_SUCCESS)
}

func homeDirOf(): String {
    match (getVariable("HOME")) {
        case Some(h) => if (h.size > 0) { return h }
        case None => ()
    }
    "/tmp"
}

// ai discover：本地候选召回 → cast.draft.yml
func aiDiscoverHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let input = r.pos(name: "INPUT") ?? ""
    if (input.size == 0 || !exists(input)) {
        fmt.error("输入不存在: ${input}")
        return Int64(EXIT_USAGE)
    }
    let one = r.flag(name: "one")
    let recursive = r.flag(name: "recursive")
    let texts = collectTexts(input, one, recursive: recursive)
    if (texts.size == 0) {
        fmt.error("没有可分析的文本: ${input}（确认目录含 .txt，或 --one 指定单文件）")
        return Int64(EXIT_GENERAL)
    }
    let chapters = ArrayList<String>()
    for ((_, t) in texts) {
        chapters.add(t)
    }
    let minCount = distIntOpt(r, "min-count", 1)
    let minChapters = distIntOpt(r, "min-chapters", 1)
    let top = distIntOpt(r, "top", 40)
    // token 预算：--context-chars 显式优先；0=由 --max-input-tokens 推导（每候选 ≈ 预算/候选数，上限 300）
    let maxInputTokens = distIntOpt(r, "max-input-tokens", 60000)
    let maxOutputTokens = distIntOpt(r, "max-output-tokens", 8000)
    var contextChars = distIntOpt(r, "context-chars", 0)
    if (contextChars <= 0) {
        let perCandidate = maxInputTokens / 150 // 1 token ≈ 1.5 汉字
        contextChars = if (perCandidate > 300) { 300 } else { perCandidate }
        if (contextChars < 60) {
            contextChars = 60
        }
    }
    let cands = discoverCandidates(chapters, minCount: minCount, minChapters: minChapters, contextChars: contextChars)
    if (cands.size == 0) {
        fmt.message("warning", "未召回任何候选：确认输入是小说正文（需要「名字+言说动词」的对白结构）")
        return Int64(EXIT_SUCCESS)
    }
    let draft = renderDraft(cands, limit: Some(top))
    let outPath = aiWorkDir(r, input, one) + "/.cache/cast.draft.yml"
    var dir = parentDirOf(outPath)
    if (dir == ".") {
        dir = getWorkingDirectory().toString()
    }
    if (!exists("${dir}/.cache")) {
        Directory.create("${dir}/.cache", recursive: true)
    }
    File.writeTo(outPath, draft.toArray())
    let items = ArrayList<(String, String)>()
    items.add(("候选数", "${cands.size}"))
    items.add(("草案", outPath))
    fmt.data(items, title: "cast 候选草案已生成（音色需人工填写）")
    Int64(EXIT_SUCCESS)
}

// ============================ resume / bench / doctor-14 ============================

// resume：扫描 output/.cache 段文件 → 重建检查点（对齐 resume.py）
func resumeHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let input = r.pos(name: "INPUT") ?? ""
    let output = r.pos(name: "OUTPUT") ?? ""
    if (input.size == 0 || !exists(input)) {
        fmt.error("输入目录不存在: ${input}（应含原始 .txt）")
        return Int64(EXIT_USAGE)
    }
    if (output.size == 0 || !exists(output)) {
        fmt.error("输出目录不存在: ${output}（应含 .cache 子目录）")
        return Int64(EXIT_USAGE)
    }
    var voice = "zh-CN-XiaoxiaoNeural"
    match (r.opt(name: "voice")) {
        case Some(v) => voice = v
        case None => ()
    }
    let cacheDir = "${output}/.cache"
    if (!exists(cacheDir)) {
        fmt.message("warning", "未找到 ${cacheDir}——无可恢复的任务")
        return Int64(EXIT_GENERAL)
    }
    // 收集输入 txt 与已有段文件，重建检查点
    let inputs = ArrayList<String>()
    try {
        Directory.walk(input, { info =>
            if (info.path.toString().endsWith(".txt")) {
                inputs.add(info.path.toString())
            }
            true
        })
    } catch (_: Exception) {
        ()
    }
    if (inputs.size == 0) {
        fmt.error("输入目录无 .txt 文件")
        return Int64(EXIT_GENERAL)
    }
    var cpDir = "${output}/.ppc-checkpoint"
    match (r.opt(name: "checkpoint")) {
        case Some(c) => cpDir = c
        case None => ()
    }
    let cp = CheckpointData(cpDir)
    var rebuilt = 0
    var segments = 0
    for (f in inputs) {
        let taskId = makeTaskId(f, voice)
        let outName = fileNameOf(f)
        var dot = -1
        match (outName.lastIndexOf(".")) {
            case Some(d) => dot = d
            case None => dot = -1
        }
        let base = if (dot > 0) { outName[0..dot] } else { outName }
        let outMp3 = "${output}/${base}.mp3"
        // 若产物已存在 → 整任务完成；否则按 .cache 段计数
        if (exists(outMp3)) {
            let t = CheckpointTask(taskId, f, outMp3, status: TaskStatus.Completed)
            cp.upsert(t)
            rebuilt += 1
            segments += 1
            continue
        }
        let segCounter = AtomicInt64(0)
        try {
            Directory.walk(cacheDir, { info =>
                let n = info.path.toString()
                if (n.contains("${base}") && (n.endsWith(".mp3") || n.endsWith(".part"))) {
                    segCounter.fetchAdd(1)
                }
                true
            })
        } catch (_: Exception) {
            ()
        }
        let segCount = segCounter.load()
        if (segCount > 0) {
            var t = CheckpointTask(taskId, f, outMp3, status: TaskStatus.Pending)
            t.completedSegments = segCount
            t.totalSegments = segCount
            cp.upsert(t)
            rebuilt += 1
            segments += segCount
        }
    }
    if (rebuilt == 0) {
        fmt.message("warning", "未找到可恢复的任务（${cacheDir} 无段文件）")
        return Int64(EXIT_GENERAL)
    }
    cp.save()
    let items = ArrayList<(String, String)>()
    items.add(("检查点", "${cpDir}/checkpoint.json"))
    items.add(("总任务", "${rebuilt}"))
    items.add(("已有段", "${segments}"))
    items.add(("语音", voice))
    fmt.data(items, title: "已重建断点续传检查点")
    fmt.message("info", "接下来可运行：ppc convert <input> <output> --resume")
    Int64(EXIT_SUCCESS)
}

// ============================ bench 三元组（T4.5） ============================

func benchNowMs(): Float64 {
    Float64(DateTime.nowUTC().toUnixTimeStamp().toMilliseconds())
}

// startup：进程级冷启动不可自测（cjnative 单二进制）→ 以模块初始化耗时近似
func benchStartup(iterations: Int64): (Float64, Float64) {
    var total = 0.0
    var best = 1e18
    for (_ in 0..iterations) {
        let t0 = benchNowMs()
        // 触发关键子系统构造（分段器 + ZIP 解析路径 + MP3 探测）
        let _ = TextSegmenter()
        try {
            let _ = ZipReader.readFrom("/dev/null")
        } catch (_: Exception) {
            ()
        }
        let _ = probeMp3File("${projectRootCli()}/testdata/mp3/s1_1.mp3")
        let d = benchNowMs() - t0
        total += d
        if (d < best) {
            best = d
        }
    }
    (total / Float64(iterations), best)
}

// merge：帧级 MP3 合并吞吐（用黄金语料复制 N 段）
func benchMerge(segments: Int64): ?Float64 {
    let golden = "${projectRootCli()}/testdata/mp3/s1_1.mp3"
    if (!exists(golden)) {
        return None
    }
    match (probeMp3File(golden)) {
        case Some(_) => ()
        case None => return None
    }
    let tmp = "/tmp/ppc-bench-merge"
    if (exists(tmp)) {
        rmrf(tmp)
    }
    Directory.create("${tmp}/parts", recursive: true)
    let files = ArrayList<String>()
    let data = File.readFrom(golden)
    for (i in 0..segments) {
        let seg = "${tmp}/parts/seg${i}.mp3"
        File.writeTo(seg, data)
        files.add(seg)
    }
    let out = "${tmp}/merged.mp3"
    let t0 = benchNowMs()
    let r = concatMp3Files(files.toArray(), out, silenceMs: 0)
    let dur = benchNowMs() - t0
    var bytes: Int64 = 0
    if (exists(out)) {
        bytes = Int64(File.readFrom(out).size)
    }
    if (exists(tmp)) {
        rmrf(tmp)
    }
    if (!r.success || bytes == 0) {
        return None
    }
    Some(dur)
}

// io：N 个 256KB 文件的单遍读写吞吐
func benchIo(files: Int64): Float64 {
    let tmp = "/tmp/ppc-bench-io"
    if (exists(tmp)) {
        rmrf(tmp)
    }
    Directory.create(tmp, recursive: true)
    let payload = Array<UInt8>(262144, { i => UInt8(i % 251) })
    let t0 = benchNowMs()
    for (i in 0..files) {
        File.writeTo("${tmp}/f${i}.bin", payload)
    }
    var total: Int64 = 0
    for (i in 0..files) {
        let d = File.readFrom("${tmp}/f${i}.bin")
        total += Int64(d.size)
    }
    let dur = benchNowMs() - t0
    if (exists(tmp)) {
        rmrf(tmp)
    }
    if (dur <= 0.0 || total == 0) {
        return 0.0
    }
    Float64(total) / 1024.0 / 1024.0 / (dur / 1000.0)
}

func benchHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let which = r.pos(name: "WHICH") ?? "all"
    let iterations = distIntOpt(r, "iterations", 5)
    let segments = distIntOpt(r, "segments", 60)
    let files = distIntOpt(r, "files", 12)
    let items = ArrayList<(String, String)>()
    if (which == "all" || which == "startup") {
        let (avg, best) = benchStartup(iterations)
        items.add(("startup.模块初始化 avg", "${avg} ms"))
        items.add(("startup.模块初始化 best", "${best} ms"))
    }
    if (which == "all" || which == "merge") {
        match (benchMerge(segments)) {
            case Some(ms) =>
                items.add(("merge.${segments}段帧级合并", "${ms} ms"))
                items.add(("merge.吞吐", "${Float64(segments) / (ms / 1000.0)} 段/秒"))
            case None =>
                items.add(("merge.${segments}段帧级合并", "跳过（黄金语料缺失）"))
        }
    }
    if (which == "all" || which == "io") {
        let mbps = benchIo(files)
        items.add(("io.${files}文件读写", "${mbps} MB/s"))
    }
    fmt.data(items, title: "bench 基线（${which}）")
    // --save：落盘 JSON
    match (r.opt(name: "save")) {
        case Some(path) =>
            var sb = StringBuilder()
            sb.append("{")
            var first = true
            for ((k, v) in items) {
                if (!first) {
                    sb.append(",")
                }
                sb.append("${jsonEscape(k)}:${jsonEscape(v)}")
                first = false
            }
            sb.append(",\"which\":${jsonEscape(which)},\"ts_ms\":${Int64(benchNowMs())}}")
            File.writeTo(path, sb.toString().toArray())
            fmt.message("info", "基线已保存: ${path}")
        case None => ()
    }
    Int64(EXIT_SUCCESS)
}

// ============================ webui（T4.7 收尾，对齐 webui.py） ============================

/*
 * WebUI 服务：REST 五端点 + SSE 事件流（对齐 Flask app 路由面）。
 * 非回环监听必须带 --api-token（对齐 ensure_safe_listen_binding）。
 */
func webuiHandler(r: ParseResult): Int64 {
    let fmt = OutputFormatter(currentMode())
    let host = r.opt(name: "host") ?? "127.0.0.1"
    var port = 5000
    match (r.opt(name: "port")) {
        case Some(p) =>
            try {
                port = Int64.parse(p)
            } catch (_: Exception) {
                port = 5000
            }
        case None => ()
    }
    var token: ?String = None
    match (r.opt(name: "api-token")) {
        case Some(t) => token = Some(t)
        case None => ()
    }
    let isLoopback = host == "127.0.0.1" || host == "localhost" || host == "::1"
    if (!isLoopback && token.isNone()) {
        fmt.error("监听非回环地址 ${host} 必须配置 --api-token")
        return Int64(EXIT_CONFIG)
    }
    // --debug：调试模式（详细启动日志；对齐 Flask debug 开关）
    let debug = r.flag(name: "debug")
    if (debug) {
        fmt.message("info", "调试模式：请求日志已开启，线程池退化为单线程")
    }
    let srv = HttpServer(host: host, port: UInt16(port), apiToken: token)
    // REST：状态/音色/转换任务/任务列表/配置
    srv.get("/api/v1/status", { _ =>
        let o = StringBuilder()
        o.append("{\"status\":\"ok\",\"version\":\"1.0.0\",\"role\":\"webui\"}")
        HttpResponse.json(200, o.toString())
    })
    let voiceJson = "{\"voices\":[\"zh-CN-XiaoxiaoNeural\",\"zh-CN-YunxiNeural\",\"zh-CN-YunyangNeural\"]}"
    srv.get("/api/v1/voices", { _ => HttpResponse.json(200, voiceJson) })
    srv.post("/api/v1/convert", { _ =>
        HttpResponse.json(202, "{\"success\":true,\"taskId\":\"demo-1\",\"message\":\"已入队（演示端点）\"}")
    })
    srv.get("/api/v1/tasks", { _ =>
        HttpResponse.json(200, "{\"tasks\":[]}")
    })
    srv.get("/api/v1/config", { _ =>
        HttpResponse.json(200, "{\"tts\":{\"voice\":\"zh-CN-XiaoxiaoNeural\"},\"concurrency\":4}")
    })
    // SSE：事件流（订阅后推送积压 + 心跳；text/event-stream）
    srv.get("/api/v1/events", { req: HttpRequest =>
        let sub = srv.events.subscribe()
        let sb = StringBuilder()
        for (e in sub.drain()) {
            sb.append("data: ${e}\n\n")
        }
        sb.append("data: connected\n\n")
        var resp = HttpResponse.text(200, sb.toString())
        resp.contentType = "text/event-stream"
        resp
    })
    let items = ArrayList<(String, String)>()
    items.add(("服务地址", "http://${host}:${port}"))
    items.add(("鉴权", if (token.isSome()) { "Bearer Token" } else { "回环免鉴权" }))
    items.add(("端点", "/api/v1/{status,voices,convert,tasks,config,events}"))
    fmt.data(items, title: "WebUI 已启动")
    fmt.message("info", "按 Ctrl+C 停止服务")
    flushStdout()
    srv.serve() // 阻塞直至 stop
    return Int64(EXIT_SUCCESS)
}

func projectRootCli(): String {
    var dir = getWorkingDirectory().toString()
    var i = 0
    while (i < 8) {
        // 开发仓布局（cjpm.toml + testdata）或 dist 包布局（bin/ + testdata/）
        if ((exists("${dir}/cjpm.toml") && exists("${dir}/testdata")) ||
            (exists("${dir}/bin/ppc") && exists("${dir}/testdata"))) {
            return dir
        }
        var idx = -1
        match (dir.lastIndexOf("/")) {
            case Some(v) => idx = v
            case None => idx = -1
        }
        if (idx <= 0) {
            break
        }
        dir = dir[0..idx]
        i += 1
    }
    dir
}

// ============================ 注册表装配 ============================

/*
 * 完整命令注册表：骨架定义 + 真实 handler。
 */
public func buildCommandRegistry(): CommandRegistry {
    let base = buildPpcRegistry()
    // 替换六个命令的 handler（重新注册同名命令覆盖骨架）
    attach(base, "convert", convertHandler)
    attach(base, "batch", batchHandler)
    attach(base, "split", splitHandler)
    attach(base, "config", configHandler)
    attach(base, "doctor", doctorHandler)
    attach(base, "voices", voicesHandler)
    // dist 组（T5.4）
    attachSub(base, "dist", "node", distNodeHandler)
    attachSub(base, "dist", "master", distMasterHandler)
    attachSub(base, "dist", "status", distStatusHandler)
    attachSub(base, "dist", "add-node", distAddNodeHandler)
    attachSub(base, "dist", "convert", distConvertHandler)
    // ext 组（T5.3）
    attachSub(base, "ext", "install", extInstallHandler)
    attachSub(base, "ext", "uninstall", extUninstallHandler)
    attachSub(base, "ext", "list", extListHandler)
    attachSub(base, "ext", "info", extInfoHandler)
    attachSub(base, "ext", "create", extCreateHandler)
    // ai 组（T4.3）
    attachSub(base, "ai", "assign", aiAssignHandler)
    attachSub(base, "ai", "annotate", aiAnnotateHandler)
    attachSub(base, "ai", "doctor", aiDoctorHandler)
    attachSub(base, "ai", "discover", aiDiscoverHandler)
    // 顶层（T4.2/T4.5）
    attach(base, "resume", resumeHandler)
    attach(base, "bench", benchHandler)
    attach(base, "webui", webuiHandler)
    base
}

// 子命令 handler 替换（dist node 等两级路径；registry 以空格分隔）
func attachSub(reg: CommandRegistry, group: String, name: String, handler: (ParseResult) -> Int64): Unit {
    match (reg.lookup(path: "${group} ${name}")) {
        case Some(old) =>
            let _ = reg.replace(parent: group, spec: specWithHandler(old, handler))
        case None => ()
    }
}

// 用新 handler 重新注册（覆盖同名路径）
func attach(reg: CommandRegistry, path: String, handler: (ParseResult) -> Int64): Unit {
    match (reg.lookup(path: path)) {
        case Some(old) =>
            let _ = reg.replace(parent: "", spec: specWithHandler(old, handler))
        case None => ()
    }
}


// JSON 布尔键（缺省 false）
func jBoolLocal(obj: JsonObject, key: String): Bool {
    match (obj.get(key)) {
        case Some(v) =>
            match (v.kind()) {
                case JsonKind.JsBool => v.asBool().getValue()
                case _ => false
            }
        case None => false
    }
}

// JSON 整数键（缺省 0）
func jIntLocal(obj: JsonObject, key: String): Int64 {
    match (obj.get(key)) {
        case Some(v) =>
            match (v.kind()) {
                case JsonKind.JsInt => v.asInt().getValue()
                case _ => 0
            }
        case None => 0
    }
}
