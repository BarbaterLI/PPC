package ppc_audio

/*
 * MP3 章节书签（M3 / T3.5）。
 *
 * 对齐 Python: src/audio/mp3_book.py。
 *  - buildChapterTag：ID3v2.4 头部（CTOC + CHAP + 可选文本标签）
 *  - mergeChaptersToBook：零解码合并章节为整书（双栈章节信息：
 *    Xing/Info TOC + ID3v2 CHAP），逐章剥离源 Xing 帧
 * 不可探测/参数不一致 → degradedReason（调用方回退常规合并，fallback 原则）。
 */

import std.collection.ArrayList
import std.fs.File
import std.fs.exists
import std.fs.removeIfExists

// Xing TOC 所需的最小帧开销（magic+flags+frames+bytes+100 字节 TOC）
const XING_FRAME_OVERHEAD_BYTES: Int64 = 120

public struct BookChapter {
    public let title: String
    public let path: String

    public init(title: String, path: String) {
        this.title = title
        this.path = path
    }
}

public struct BookMeta {
    public var album: String = ""
    public var title: String = ""
    public var artist: String = ""
    public var genre: String = ""
    public var embed: Bool = true // false = 不嵌标题子帧（时间轴 only）

    public init() {}
}

public struct BookResult {
    public let success: Bool
    public let outputPath: Option<String>
    public let durationSeconds: Float64
    public let chapterCount: Int64
    public let error: Option<String>
    public let degradedReason: Option<String>

    public init(success: Bool, outputPath!: Option<String> = None,
        durationSeconds!: Float64 = 0.0, chapterCount!: Int64 = 0,
        error!: Option<String> = None, degradedReason!: Option<String> = None) {
        this.success = success
        this.outputPath = outputPath
        this.durationSeconds = durationSeconds
        this.chapterCount = chapterCount
        this.error = error
        this.degradedReason = degradedReason
    }
}

// ============================ ID3v2.4 帧构造 ============================

func synchsafe(n: Int64): Array<UInt8> {
    [UInt8((n >> 21) & 0x7F), UInt8((n >> 14) & 0x7F), UInt8((n >> 7) & 0x7F), UInt8(n & 0x7F)]
}

// 元素 ID：Latin-1 + NUL 终结（v2.4 惯例）
func cstr(s: String): Array<UInt8> {
    var out = ArrayList<UInt8>()
    for (r in s.toRuneArray()) {
        let c = UInt32(r)
        if (c == 0u32) {
            out.add(0x3Fu8) // NUL → '?'
        } else if (c <= 0xFFu32) {
            out.add(UInt8(c))
        } else {
            out.add(0x3Fu8) // 非 Latin-1 → '?'
        }
    }
    out.add(0u8)
    out.toArray()
}

func concatBytes(parts: Array<Array<UInt8>>): Array<UInt8> {
    var total = 0
    for (p in parts) {
        total += p.size
    }
    let out = Array<UInt8>(total, { _ => 0u8 })
    var off = 0
    for (p in parts) {
        for (i in 0..p.size) {
            out[off + i] = p[i]
        }
        off += p.size
    }
    out
}

// ID3v2.4 帧：ID + synchsafe(len) + 2 字节 flags + body
func id3Frame(frameId: String, body: Array<UInt8>, flags!: UInt8 = 0u8): Array<UInt8> {
    let id = ArrayList<UInt8>()
    for (r in frameId.toRuneArray()) {
        id.add(UInt8(UInt32(r)))
    }
    let parts = [id.toArray(), synchsafe(body.size), [flags, 0u8], body]
    concatBytes(parts)
}

// v2.4 单值文本（编码 3=UTF-8 + NUL 终止）
func textFrame(frameId: String, text: String): Array<UInt8> {
    var body = ArrayList<UInt8>()
    body.add(0x03u8)
    for (b in text.toArray()) {
        body.add(b)
    }
    body.add(0u8)
    id3Frame(frameId, body.toArray())
}

func u32beBytes(v: Int64): Array<UInt8> {
    let u = UInt32(v)
    [UInt8((u >> 24) & 0xFFu32), UInt8((u >> 16) & 0xFFu32), UInt8((u >> 8) & 0xFFu32), UInt8(u & 0xFFu32)]
}

func i32beBytes(v: Int64): Array<UInt8> {
    u32beBytes(v & 0xFFFFFFFF)
}

/*
 * CHAP 帧：element_id\0 | start(4) | end(4) | start_off(4) | end_off(4) | 子帧。
 * 子元素 ID 留空（FFmpeg 兼容：写 \x00\x00 会位移时间轴）。
 */
func chapFrame(elementId: String, title: String, startMs: Int64, endMs: Int64): Array<UInt8> {
    var body = ArrayList<UInt8>()
    for (b in cstr(elementId)) {
        body.add(b)
    }
    for (b in u32beBytes(if (startMs > 0) { startMs } else { 0 })) {
        body.add(b)
    }
    for (b in u32beBytes(if (endMs > 0) { endMs } else { 0 })) {
        body.add(b)
    }
    for (b in i32beBytes(-1)) {
        body.add(b) // start_offset: -1 = 按时间定位
    }
    for (b in i32beBytes(-1)) {
        body.add(b) // end_offset
    }
    if (title.size > 0) {
        for (b in textFrame("TIT2", title)) {
            body.add(b)
        }
    }
    id3Frame("CHAP", body.toArray())
}

// 构造 ID3v2.4 头部：CTOC + 每章 CHAP（含标题子帧）+ 可选文本标签
public func buildChapterTag(chapters: ArrayList<(String, Int64, Int64)>,
    meta: Option<BookMeta>): Array<UInt8> {
    var frames = ArrayList<Array<UInt8>>()
    let tocId = "ppctoc"
    var tocBody = ArrayList<UInt8>()
    for (b in cstr(tocId)) {
        tocBody.add(b)
    }
    tocBody.add(0x03u8) // FFmpeg muxer 实机写值（top-level + complete）
    tocBody.add(UInt8(chapters.size))
    for (i in 0..chapters.size) {
        for (b in cstr("ppcch${i}")) {
            tocBody.add(b)
        }
    }
    frames.add(id3Frame("CTOC", tocBody.toArray()))
    for (i in 0..chapters.size) {
        let (title, startMs, endMs) = chapters[i]
        var embedTitle = title
        match (meta) {
            case Some(m) =>
                if (!m.embed) {
                    embedTitle = ""
                }
            case None => ()
        }
        frames.add(chapFrame("ppcch${i}", embedTitle, startMs, endMs))
    }
    match (meta) {
        case Some(m) =>
            if (m.embed) {
                let pairs: Array<(String, String)> = [("TALB", m.album), ("TIT2", m.title),
                    ("TPE1", m.artist), ("TCON", m.genre), ("TSSE", "PPC_NEXT")]
                for ((fid, value) in pairs) {
                    if (value.size > 0) {
                        frames.add(textFrame(fid, value))
                    }
                }
                var joined = ""
                var first = true
                for ((t, _, _) in chapters) {
                    if (t.size > 0) {
                        if (!first) {
                            joined += " · "
                        }
                        joined += t
                        first = false
                    }
                }
                if (joined.size > 0) {
                    frames.add(textFrame("TIT3", joined))
                }
            }
        case None => ()
    }
    var size = 0
    for (f in frames) {
        size += f.size
    }
    let head = [0x49u8, 0x44u8, 0x33u8, 0x04u8, 0x00u8, 0x00u8] // "ID3" + v2.4 + flags
    var parts = ArrayList<Array<UInt8>>()
    parts.add(head)
    parts.add(synchsafe(size))
    for (f in frames) {
        parts.add(f)
    }
    concatBytes(parts.toArray())
}

// ============================ Xing 帧处理 ============================

func sideInfoLen(params: Mp3FrameParams): Int64 {
    if (params.mpegVersion == 3) {
        return if (params.channels == 2) { 32 } else { 17 }
    }
    return if (params.channels == 2) { 17 } else { 9 }
}

func xingPayloadOffset(params: Mp3FrameParams): Int64 {
    4 + sideInfoLen(params)
}

// 帧长（Python frame_len_of，同 concat.cj frameLenOf 但公开版）
public func bookFrameLenOf(params: Mp3FrameParams): Int64 {
    (params.samplesPerFrame / 8) * (params.bitrateKbps * 1000) / params.sampleRate
}

/*
 * 剥离章节源首帧内的 Xing/Info 标签（整书只保留统一重写的那个）。
 * magic 与 flags/frames/bytes 字段整体清零；未命中原样返回。
 */
func stripXingHeader(buf: Array<UInt8>, params: Mp3FrameParams): Array<UInt8> {
    let off = xingPayloadOffset(params)
    let headEnd = if (off + 16 <= buf.size) { off + 16 } else { buf.size }
    var idx = -1
    var i = off
    while (i + 4 <= headEnd) {
        if (buf[i] == 0x58u8 && buf[i + 1] == 0x69u8 && buf[i + 2] == 0x6Eu8 && buf[i + 3] == 0x67u8) {
            idx = i // "Xing"
            break
        }
        if (buf[i] == 0x49u8 && buf[i + 1] == 0x6Eu8 && buf[i + 2] == 0x66u8 && buf[i + 3] == 0x6Fu8) {
            idx = i // "Info"
            break
        }
        i += 1
    }
    if (idx < 0) {
        return buf
    }
    let base = idx
    if (base + 16 > buf.size) {
        return buf
    }
    let frameLen = bookFrameLenOf(params)
    let copyLen = if (frameLen < buf.size) { frameLen } else { buf.size }
    // frame = buf[0..frameLen]（不足补零），清零 [base, base+16)
    let outLen = frameLen + (buf.size - copyLen)
    let out = Array<UInt8>(outLen, { _ => 0u8 })
    for (j in 0..copyLen) {
        out[j] = buf[j]
    }
    var k = base
    while (k < base + 16 && k < frameLen) {
        out[k] = 0u8
        k += 1
    }
    for (j in copyLen..buf.size) {
        out[frameLen + (j - copyLen)] = buf[j]
    }
    out
}

// 帧头整数（Python _frame_header_int）
func frameHeaderInt(params: Mp3FrameParams): UInt32 {
    let table1 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
    let table2 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
    let table = if (params.mpegVersion == 3) { table1 } else { table2 }
    var brIdx = -1
    for (i in 0..table.size) {
        if (table[i] == params.bitrateKbps) {
            brIdx = i
            break
        }
    }
    if (brIdx < 0) {
        brIdx = 1
    }
    var srIdx = 0
    if (params.mpegVersion == 3) {
        srIdx = match (params.sampleRate) {
            case 44100 => 0
            case 48000 => 1
            case 32000 => 2
            case _ => 0
        }
    } else if (params.mpegVersion == 2) {
        srIdx = match (params.sampleRate) {
            case 22050 => 0
            case 24000 => 1
            case 16000 => 2
            case _ => 0
        }
    } else {
        srIdx = match (params.sampleRate) {
            case 11025 => 0
            case 12000 => 1
            case 8000 => 2
            case _ => 0
        }
    }
    let channelMode = if (params.channels == 1) { 0x3u32 } else { 0x0u32 }
    (0x7FFu32 << 21) | ((UInt32(params.mpegVersion) & 0x3u32) << 19) | (0x1u32 << 17) |
        (0x1u32 << 16) | (UInt32(brIdx) << 12) | (UInt32(srIdx) << 10) | (channelMode << 6)
}

// 100 点帧位置表：线性 + 章节边界吸附
func buildXingToc(startFrames: ArrayList<Int64>, totalFrames: Int64): Array<UInt8> {
    let toc = Array<UInt8>(100, { i =>
        let v = roundHalfEven(256.0 * Float64(i + 1) / 100.0)
        UInt8(if (v > 255) { 255 } else if (v < 0) { 0 } else { v })
    })
    for (i in 1..startFrames.size) {
        let f = startFrames[i]
        var slot = Int64(Float64(f) / Float64(totalFrames) * 100.0)
        if (slot > 99) {
            slot = 99
        }
        if (slot < 0) {
            slot = 0
        }
        var v = roundHalfEven(256.0 * Float64(f) / Float64(totalFrames))
        if (v > 255) {
            v = 255
        }
        if (v < 0) {
            v = 0
        }
        if (UInt8(v) > toc[slot]) {
            toc[slot] = UInt8(v)
        }
    }
    // 单调不减
    for (i in 1..100) {
        if (toc[i] < toc[i - 1]) {
            toc[i] = toc[i - 1]
        }
    }
    toc
}

// 合成整书 Xing 信息帧（flags=frames|bytes|TOC）
func buildXingFrame(params: Mp3FrameParams, totalFrames: Int64, totalBytes: Int64,
    startFrames: ArrayList<Int64>): Array<UInt8> {
    let payloadOff = xingPayloadOffset(params)
    let frameLen = bookFrameLenOf(params)
    let frame = Array<UInt8>(frameLen, { _ => 0u8 })
    let hdr = frameHeaderInt(params)
    frame[0] = UInt8((hdr >> 24) & 0xFFu32)
    frame[1] = UInt8((hdr >> 16) & 0xFFu32)
    frame[2] = UInt8((hdr >> 8) & 0xFFu32)
    frame[3] = UInt8(hdr & 0xFFu32)
    // "Xing"
    frame[payloadOff] = 0x58u8
    frame[payloadOff + 1] = 0x69u8
    frame[payloadOff + 2] = 0x6Eu8
    frame[payloadOff + 3] = 0x67u8
    writeU32BeAt(frame, payloadOff + 4, 0x7u32)
    writeU32BeAt(frame, payloadOff + 8, UInt32(totalFrames))
    writeU32BeAt(frame, payloadOff + 12, UInt32(totalBytes))
    let toc = buildXingToc(startFrames, totalFrames)
    for (i in 0..100) {
        frame[payloadOff + 16 + i] = toc[i]
    }
    frame
}

func writeU32BeAt(d: Array<UInt8>, off: Int64, v: UInt32): Unit {
    d[off] = UInt8((v >> 24) & 0xFFu32)
    d[off + 1] = UInt8((v >> 16) & 0xFFu32)
    d[off + 2] = UInt8((v >> 8) & 0xFFu32)
    d[off + 3] = UInt8(v & 0xFFu32)
}

// ============================ 整书合并 ============================

/*
 * 零解码合并章节为带章节标记的整书 MP3（双栈：Xing TOC + ID3v2 CHAP）。
 * 失败/降级 → BookResult(success=false, degradedReason=...)，调用方回退常规合并。
 */
public func mergeChaptersToBook(chapters: ArrayList<BookChapter>, outputPath: String,
    meta!: Option<BookMeta> = None, silenceMs!: Int64 = 0): BookResult {
    // 有效章节过滤
    let valid = ArrayList<BookChapter>()
    for (c in chapters) {
        if (exists(c.path)) {
            let sz = match (probeMp3File(c.path)) {
                case Some(p) => p.audioEnd - p.audioStart
                case None => 0
            }
            if (sz > 0) {
                valid.add(c)
            }
        }
    }
    if (valid.size == 0) {
        return BookResult(false, error: Some("没有有效章节文件"), degradedReason: Some("no-input"))
    }
    let typed = ArrayList<Mp3Probe>()
    for (c in valid) {
        match (probeMp3File(c.path)) {
            case Some(p) => typed.add(p)
            case None => return BookResult(false, degradedReason: Some("unprobeable"))
        }
    }
    let key0 = typed[0].params.key()
    for (p in typed) {
        if (p.params.key() != key0) {
            return BookResult(false, degradedReason: Some("params-mismatch"))
        }
    }
    let params = typed[0].params
    let msPerFrame = Float64(params.samplesPerFrame) * 1000.0 / Float64(params.sampleRate)
    let frameLen = bookFrameLenOf(params)
    if (frameLen < XING_FRAME_OVERHEAD_BYTES + sideInfoLen(params)) {
        return BookResult(false, degradedReason: Some("frame-too-small-for-xing"))
    }
    var gapBytes: Option<Array<UInt8>> = None
    var gapFrames = 0
    if (silenceMs > 0) {
        let g = silentFramesForMs(params, silenceMs)
        gapBytes = Some(g)
        gapFrames = g.size / frameLen
    }
    try {
        let timeline = ArrayList<(String, Int64, Int64)>()
        let startFrames = ArrayList<Int64>()
        var cursorFrames = 1 // 第 0 帧 = Xing 信息帧
        let audioParts = ArrayList<Array<UInt8>>()
        for (idx in 0..valid.size) {
            let chapter = valid[idx]
            let probe = typed[idx]
            startFrames.add(cursorFrames)
            let startMs = Int64(Float64(cursorFrames - 1) * msPerFrame)
            let raw = File.readFrom(chapter.path)
            // audio 段（audio_start..audio_end）+ 剥离源 Xing 头
            var buf = Array<UInt8>(probe.audioEnd - probe.audioStart, { i => raw[probe.audioStart + i] })
            buf = stripXingHeader(buf, params)
            audioParts.add(buf)
            cursorFrames += probe.frameCount
            timeline.add((chapter.title, startMs, Int64(Float64(cursorFrames - 1) * msPerFrame)))
            match (gapBytes) {
                case Some(g) =>
                    if (idx < valid.size - 1) {
                        audioParts.add(g)
                        cursorFrames += gapFrames
                    }
                case None => ()
            }
        }
        let totalFrames = cursorFrames
        let tag = if (timeline.size > 0) {
            buildChapterTag(timeline, meta)
        } else {
            Array<UInt8>(0, { _ => 0u8 })
        }
        var audioSize = 0
        for (p in audioParts) {
            audioSize += p.size
        }
        let xingFrame = buildXingFrame(params, totalFrames, tag.size + bookFrameLenOf(params) + audioSize,
            startFrames)
        removeIfExists(outputPath)
        let out = File.create(outputPath)
        try {
            out.write(tag)
            out.write(xingFrame)
            for (p in audioParts) {
                out.write(p)
            }
        } finally {
            out.close()
        }
        let totalMs = Float64(totalFrames - 1) * msPerFrame
        return BookResult(true, outputPath: Some(outputPath),
            durationSeconds: totalMs / 1000.0, chapterCount: timeline.size)
    } catch (e: Exception) {
        return BookResult(false, error: Some("${e}"), degradedReason: Some("io"))
    }
}
