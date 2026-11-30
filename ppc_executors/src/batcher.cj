package ppc_executors

/*
 * 批处理执行器 + 章节切分（M3 / T3.6）。
 *
 * 对齐 Python: src/executors/batcher.py + batcher_components.py + chapter_splitter.py + splitter_core.py。
 *  - ChapterSplitter：按章标题模式切大文件（对齐 _CHAPTER_PATTERNS 核心）
 *  - FileCollector：目录扫描（*.txt，排除输出目录）
 *  - BatcherExecutor：逐文件 execute + 汇总（断点续传跳过已完成）+ 失败隔离
 */

import std.collection.ArrayList
import std.fs.Directory
import std.fs.File
import std.fs.exists
import ppc_text.trimSpaces

// ============================ 章节切分 ============================

// 章节标题模式（对齐 Python _CHAPTER_PATTERNS 的中文主模式）
// "第[一二两三...零〇0-9]+[章篇节回卷集部]"
public func isChapterHeading(line: String): Bool {
    let t = trimSpaces(line)
    if (t.size == 0) {
        return false
    }
    let rs = t.toRuneArray()
    if (rs.size < 2 || rs[0] != r'第') {
        // 英文模式：Chapter N / Part N / Prologue 等
        let head = asciiLower(t)
        if (head.startsWith("chapter ") || head.startsWith("part ")) {
            return true
        }
        if (t == "序章" || t == "序" || t == "引子" || t == "后记" || t == "前言" || t == "附录" ||
            head == "prologue" || head == "epilogue") {
            return true
        }
        return isNumberedHeading(rs)
    }
    // 第 + [空白] + 数字/中文数 + [空白] + 章节量词（对齐 \s* 容忍）
    let numChars = "一二两三四五六七八九十百千万亿零〇0123456789"
    let numRs = numChars.toRuneArray()
    let unitChars = "章篇节回集部卷"
    let unitRs = unitChars.toRuneArray()
    var i = 1
    while (i < rs.size && (rs[i] == r' ' || rs[i] == r'\t' || rs[i] == r'　')) {
        i += 1
    }
    var numLen = 0
    while (i < rs.size) {
        var isNum = false
        for (n in numRs) {
            if (rs[i] == n) {
                isNum = true
                break
            }
        }
        if (!isNum) {
            break
        }
        numLen += 1
        i += 1
    }
    while (i < rs.size && (rs[i] == r' ' || rs[i] == r'\t' || rs[i] == r'　')) {
        i += 1
    }
    if (numLen == 0 || i >= rs.size) {
        return false
    }
    for (u in unitRs) {
        if (rs[i] == u) {
            return true
        }
    }
    return false
}

/*
 * 网文数字编号标题：行首 3-4 位数字（如 "001好吧我是女娲" / 纯编号行 "043" / "328PK"）。
 * 防误判约束：标题部分不超过 15 码点；仅含句段终结符（。；：）的行视为正文
 * （标题尾部 ？！，等语气/停顿标点允许，如 "079曝光？！"）。
 */
func isNumberedHeading(rs: Array<Rune>): Bool {
    var d = 0
    while (d < rs.size && rs[d] >= r'0' && rs[d] <= r'9') {
        d += 1
    }
    if (d < 3 || d > 4) {
        return false
    }
    // 纯编号独立行（源文件标题佚失，编号即标题）
    if (d == rs.size) {
        return true
    }
    // 数字后必须直接跟标题首字（非空白；ASCII 仅允许字母，如 "328PK"）
    let c = rs[d]
    if (c == r' ' || c == r'\t' || c == r'　') {
        return false // "001 标题" 带空格形式不在本模式处理
    }
    let cv = UInt32(c)
    if (cv < 0x80u32 && !(c >= r'A' && c <= r'Z') && !(c >= r'a' && c <= r'z')) {
        return false // ASCII 数字/标点衔接视为正文，防误判
    }
    // 标题部分长度受限（网文章节标题绝大多数 ≤15 字）
    if (rs.size - d > 15) {
        return false
    }
    // 仅禁句段终结符（。；：），允许标题中的 ？！，、
    let punctRs = "。；：".toRuneArray()
    for (r in rs) {
        for (p in punctRs) {
            if (r == p) {
                return false
            }
        }
    }
    return true
}

public class ChapterSplitter {
    private let minChapterLines: Int64

    public init(minChapterLines!: Int64 = 3) {
        this.minChapterLines = minChapterLines
    }

    /*
     * 按章节标题切分为 (标题, 内容) 列表。
     * 无章节标题 → 单章（标题 = 文件名或"全文"）。
     * 短于 minChapterLines 行的章节并入前章（避免碎片）。
     */
    public func split(text: String, fallbackTitle!: String = "全文"): ArrayList<(String, String)> {
        let out = ArrayList<(String, String)>()
        let rawLines = text.split("\n", removeEmpty: false)
        let lines = ArrayList<String>()
        for (i in 0..rawLines.size) {
            lines.add(rawLines[i])
        }
        // 找章界
        let bounds = ArrayList<Int64>()
        for (i in 0..lines.size) {
            if (isChapterHeading(lines[i])) {
                bounds.add(i)
            }
        }
        if (bounds.size == 0) {
            out.add((fallbackTitle, text))
            return out
        }
        // 首章之前的引言（若有内容）
        if (bounds[0] > 0) {
            var pre = StringBuilder()
            for (i in 0..bounds[0]) {
                pre.append(lines[i])
                pre.append("\n")
            }
            if (trimSpaces(pre.toString()).size > 0) {
                out.add(("引言", pre.toString()))
            }
        }
        // 各章
        for (bi in 0..bounds.size) {
            let start = bounds[bi]
            let end = if (bi + 1 < bounds.size) { bounds[bi + 1] } else { lines.size }
            var body = StringBuilder()
            for (i in (start + 1)..end) {
                body.append(lines[i])
                body.append("\n")
            }
            let title = trimSpaces(lines[start])
            let bodyText = body.toString()
            // 短章并入前章
            if (out.size > 0 && end - start < this.minChapterLines) {
                let (prevTitle, prevBody) = out[out.size - 1]
                out[out.size - 1] = (prevTitle, prevBody + title + "\n" + bodyText)
            } else {
                out.add((title, bodyText))
            }
        }
        out
    }
}

// ============================ 文件收集 ============================

public class FileCollector {
    public let extensions: ArrayList<String>

    public init(extensions!: Array<String> = ["txt"]) {
        this.extensions = ArrayList<String>()
        for (e in extensions) {
            this.extensions.add(e)
        }
    }

    // 递归扫描目录（walk 回调式；文件名排序保证稳定批次序）
    public func collect(dir: String): ArrayList<String> {
        let out = ArrayList<String>()
        if (!exists(dir)) {
            return out
        }
        try {
            Directory.walk(dir, { info =>
                let name = lastSegment(info.path.toString())
                for (ext in this.extensions) {
                    if (name.endsWith(".${ext}")) {
                        out.add(info.path.toString())
                        break
                    }
                }
                true
            })
        } catch (_: Exception) {
            // 扫描失败 → 返回已收集部分（fallback）
        }
        sortStrings(out)
        out
    }
}

func lastSegment(p: String): String {
    match (p.lastIndexOf("/")) {
        case Some(i) => p[(i + 1)..p.size]
        case None => p
    }
}

func sortStrings(l: ArrayList<String>): Unit {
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

// ============================ 批处理执行器 ============================

/*
 * 批处理：目录 → 逐文件 TTSExecutor.execute → 汇总。
 * 断点续传：checkpoint 已完成的文件跳过（不重复合成）。
 * 失败隔离：隔离期内的文件跳过本轮。
 * 对齐 Python BatcherExecutor 的目录批语义（渐进并发由调用方/线程池层承接）。
 */
public class BatcherExecutor {
    private let tts: TTSExecutor
    private let collector: FileCollector
    public var quarantineSkipCount: Int64 = 0
    public var resumeSkipCount: Int64 = 0

    public init(tts: TTSExecutor, collector!: FileCollector = FileCollector()) {
        this.tts = tts
        this.collector = collector
    }

    public func executeDir(inputDir: String, outputDir: String): BatchSummary {
        var summary = BatchSummary()
        let files = this.collector.collect(inputDir)
        summary.discovered = files.size
        for (f in files) {
            let outPath = outputDir + "/" + lastSegment(f)[0..(lastSegment(f).size - 4)] + ".mp3"
            let taskId = this.tts.taskIdFor(f)
            if (this.tts.checkpoint.isCompleted(taskId) && exists(outPath)) {
                this.resumeSkipCount += 1
                summary.resumed += 1
                summary.succeeded += 1
                continue
            }
            if (this.tts.quarantine.isQuarantined(taskId)) {
                this.quarantineSkipCount += 1
                summary.quarantined += 1
                continue
            }
            let r = this.tts.execute(f, outPath)
            if (r.success) {
                summary.succeeded += 1
            } else {
                summary.failed += 1
            }
        }
        summary
    }
}

public struct BatchSummary {
    public var discovered: Int64 = 0
    public var succeeded: Int64 = 0
    public var failed: Int64 = 0
    public var resumed: Int64 = 0
    public var quarantined: Int64 = 0

    public init() {}

    public func successRate(): Float64 {
        if (discovered == 0) {
            return 0.0
        }
        Float64(succeeded) / Float64(discovered) * 100.0
    }
}

// ASCII 小写（中文场景足够）
func asciiLower(s: String): String {
    let sb = StringBuilder()
    for (r in s.toRuneArray()) {
        let c = UInt32(r)
        if (c >= 0x41u32 && c <= 0x5Au32) {
            sb.append(Rune(c + 0x20u32))
        } else {
            sb.append(r)
        }
    }
    sb.toString()
}
