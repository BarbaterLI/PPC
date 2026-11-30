package ppc_engines

import std.collection.ArrayList

/*
 * SRT 字幕组合器 —— 对齐 Python: src/engines/edge_tts/srt_composer.py + submaker.py
 * （上游基于 cdown/srt 精简版 + rany/edge-tts）
 *
 * 时间单位约定：Subtitle 内部用微秒（µs）；boundary 事件用 100ns tick，
 * 换算 µs = tick / 10。
 */

// 一条字幕
public class Subtitle {
    public var index: Int64
    public let startUs: Int64 // 微秒
    public let endUs: Int64
    public let content: String

    public init(index!: Int64, startUs!: Int64, endUs!: Int64, content!: String) {
        this.index = index
        this.startUs = startUs
        this.endUs = endUs
        this.content = content
    }
}

// 非法内容规整：去首尾空行、压缩连续空行
func makeLegalContent(content: String): String {
    var hasDoubleNl = false
    match (content.indexOf("\n\n")) {
        case Some(_) => hasDoubleNl = true
        case None => ()
    }
    if (content.size > 0 && content.toRuneArray()[0] != r'\n' && !hasDoubleNl) {
        return content
    }
    var s = content
    while (s.startsWith("\n")) {
        s = s[1..s.size]
    }
    while (s.endsWith("\n")) {
        s = s[0..s.size - 1]
    }
    let parts = s.split("\n\n")
    let sb = StringBuilder()
    for (i in 0..parts.size) {
        sb.append(parts[i])
    }
    return sb.toString()
}

// µs → SRT 时间戳 HH:MM:SS,mmm
func usToSrtTimestamp(us: Int64): String {
    var remaining = us / 1000 // 毫秒
    let ms = remaining % 1000
    remaining /= 1000
    let secs = remaining % 60
    remaining /= 60
    let mins = remaining % 60
    let hrs = remaining / 60
    return "${pad2(hrs)}:${pad2(mins)}:${pad2(secs)},${pad3(ms)}"
}

func pad2(v: Int64): String {
    if (v < 10) { return "0${v}" }
    return "${v}"
}

func pad3(v: Int64): String {
    if (v < 10) { return "00${v}" }
    if (v < 100) { return "0${v}" }
    return "${v}"
}

// 单条字幕 → SRT 块
func subtitleToSrt(sub: Subtitle): String {
    "${sub.index}\n${usToSrtTimestamp(sub.startUs)} --> ${usToSrtTimestamp(sub.endUs)}\n${makeLegalContent(sub.content)}\n\n"
}

// 排序（按 start,end,index）并跳过无用字幕，再拼接为完整 SRT 文本
public func composeSrt(subtitles: ArrayList<Subtitle>): String {
    let arr = subtitles.toArray()
    // 稳定排序：按 (startUs, endUs, index)
    let idx = Array<Int64>(arr.size, { i: Int64 => i })
    // 简单插入排序（字幕数与句数同量级，且原序多为有序）
    for (i in 1..arr.size) {
        var j = i
        while (j > 0) {
            let a = arr[idx[j - 1]]
            let b = arr[idx[j]]
            let before = a.startUs < b.startUs ||
                (a.startUs == b.startUs && (a.endUs < b.endUs ||
                (a.endUs == b.endUs && a.index <= b.index)))
            if (before) {
                break
            }
            let t = idx[j - 1]
            idx[j - 1] = idx[j]
            idx[j] = t
            j -= 1
        }
    }
    let sb = StringBuilder()
    var nextIndex = 1
    for (k in 0..arr.size) {
        let sub = arr[idx[k]]
        // 跳过规则：空内容 / start<0 / start>=end
        let blank = sub.content.trimAscii().size == 0
        if (blank || sub.startUs < 0 || sub.startUs >= sub.endUs) {
            continue
        }
        sb.append("${nextIndex}\n${usToSrtTimestamp(sub.startUs)} --> ${usToSrtTimestamp(sub.endUs)}\n${makeLegalContent(sub.content)}\n\n")
        nextIndex += 1
    }
    return sb.toString()
}

/*
 * SubMaker：消费 WordBoundary/SentenceBoundary 事件生成 SRT。
 * 对齐 Python: src/engines/edge_tts/submaker.py
 */
public class SubMaker {
    private let cues = ArrayList<Subtitle>()
    private var kind: ?String = None // 首个事件的类型（Word/Sentence 二选一）

    public init() {}

    // feed：offset/duration 单位为 100ns tick
    public func feed(kind: String, offset: Int64, duration: Int64, text: String): Unit {
        if (kind != "WordBoundary" && kind != "SentenceBoundary") {
            throw IllegalArgumentException("Invalid message type, expected 'WordBoundary' or 'SentenceBoundary'.")
        }
        match (this.kind) {
            case None => this.kind = Some(kind)
            case Some(k) =>
                if (k != kind) {
                    throw IllegalArgumentException("Expected message type '${k}', but got '${kind}'.")
                }
        }
        this.cues.add(Subtitle(
            index: this.cues.size + 1,
            startUs: offset / 10,
            endUs: (offset + duration) / 10,
            content: text,
        ))
    }

    public func getSrt(): String {
        composeSrt(this.cues)
    }
}

func isAsciiWs(b: UInt8): Bool {
    b == 0x20u8 || b == 0x09u8 || b == 0x0Au8 || b == 0x0Du8 || b == 0x0Bu8 || b == 0x0Cu8
}
