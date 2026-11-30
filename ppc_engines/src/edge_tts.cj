package ppc_engines

import std.collection.ArrayList
import std.random.Random
import std.sync.ReentrantMutex
import std.time.DateTime
import std.time.Month
import std.time.DayOfWeek
import std.env.getVariable
import std.fs.File
import std.fs.exists
import std.fs.remove
import std.process.executeWithOutput
import stdx.encoding.json.JsonValue
import stdx.encoding.json.JsonObject
import stdx.encoding.url.URL
import stdx.net.http.Client
import stdx.net.http.ClientBuilder
import stdx.net.tls.TlsClientConfig
import stdx.net.http.HttpHeaders
import stdx.net.http.WebSocket
import stdx.net.http.WebSocketFrame
import stdx.net.http.WebSocketFrameType
import stdx.log.Logger
import stdx.log.NoopLogger
import ppc_core.runCatching

/*
 * Edge TTS WebSocket 客户端（P0-1 原型）。
 *
 * 对齐 Python: src/engines/edge_tts/communicate.py（上游 edge-tts 7.3.1 协议）：
 *  - WSS 握手：TrustedClientToken + Sec-MS-GEC(v2) + Sec-MS-GEC-Version + ConnectionId
 *  - speech.config（metadataoptions + outputFormat=audio-24khz-48kbitrate-mono-mp3）
 *  - SSML 下发（X-RequestId / Content-Type / X-Timestamp / Path:ssml）
 *  - 二进制音频分片回收（2 字节大头长度 + 头区 + Path:audio）
 *  - turn.end 后按 CBR 字节数做跨分片偏移补偿
 */

const EDGE_BASE_URL = "speech.platform.bing.com/consumer/speech/synthesize/readaloud"

const CHROMIUM_FULL_VERSION = "143.0.3650.75"

// 版本串："2-<chromium 完整版本>"
public const SEC_MS_GEC_VERSION = "2-" + CHROMIUM_FULL_VERSION

// 音频时序常量（CBR 偏移补偿用）
const TICKS_PER_SECOND: Int64 = 10000000
const MP3_BITRATE_BPS: Int64 = 48000

public const EDGE_DEFAULT_VOICE = "en-US-EmmaMultilingualNeural"

let EDGE_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36" +
    " (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0"

// ---- 工具 ----

// uuid4().hex 等价：32 个随机十六进制字符（无连字符）
func connectId(rnd: Random): String {
    let bytes = Array<UInt8>(16, { _: Int64 => UInt8(rnd.nextUInt64(256u64)) })
    return toHexLower(bytes)
}

// secrets.token_hex(16).upper() 等价：32 个大写十六进制字符
func generateMuid(rnd: Random): String {
    let bytes = Array<UInt8>(16, { _: Int64 => UInt8(rnd.nextUInt64(256u64)) })
    return toHexUpper(bytes)
}

func toHexLower(d: Array<UInt8>): String {
    const DIGITS = "0123456789abcdef"
    let out = Array<UInt8>(d.size * 2, repeat: 0u8)
    for (i in 0..d.size) {
        out[i * 2] = DIGITS[Int64((d[i] >> 4) & 0xFu8)]
        out[i * 2 + 1] = DIGITS[Int64(d[i] & 0xFu8)]
    }
    return String.fromUtf8(out)
}

func monthShort(m: Month): String {
    match (m) {
        case Month.January => "Jan"
        case Month.February => "Feb"
        case Month.March => "Mar"
        case Month.April => "Apr"
        case Month.May => "May"
        case Month.June => "Jun"
        case Month.July => "Jul"
        case Month.August => "Aug"
        case Month.September => "Sep"
        case Month.October => "Oct"
        case Month.November => "Nov"
        case Month.December => "Dec"
    }
}

func dayShort(d: DayOfWeek): String {
    match (d) {
        case DayOfWeek.Monday => "Mon"
        case DayOfWeek.Tuesday => "Tue"
        case DayOfWeek.Wednesday => "Wed"
        case DayOfWeek.Thursday => "Thu"
        case DayOfWeek.Friday => "Fri"
        case DayOfWeek.Saturday => "Sat"
        case DayOfWeek.Sunday => "Sun"
    }
}

// "Sat Nov 27 2026 14:30:00 GMT+0000 (Coordinated Universal Time)"
func dateToString(): String {
    let now = DateTime.nowUTC()
    let day = if (now.dayOfMonth < 10) { "0${now.dayOfMonth}" } else { "${now.dayOfMonth}" }
    let hh = if (now.hour < 10) { "0${now.hour}" } else { "${now.hour}" }
    let mm = if (now.minute < 10) { "0${now.minute}" } else { "${now.minute}" }
    let ss = if (now.second < 10) { "0${now.second}" } else { "${now.second}" }
    return "${dayShort(now.dayOfWeek)} ${monthShort(now.month)} ${day} ${now.year} ${hh}:${mm}:${ss} GMT+0000 (Coordinated Universal Time)"
}

// xml escape（对齐 xml.sax.saxutils.escape：& < >）
func xmlEscape(s: String): String {
    let sb = StringBuilder()
    for (r in s.toRuneArray()) {
        if (r == r'&') {
            sb.append("&amp;")
        } else if (r == r'<') {
            sb.append("&lt;")
        } else if (r == r'>') {
            sb.append("&gt;")
        } else {
            sb.append(r)
        }
    }
    return sb.toString()
}

// xml unescape（&amp; &lt; &gt; &quot; &apos; 与十进制/十六进制数字实体）
func xmlUnescape(s: String): String {
    let sb = StringBuilder()
    let runes = s.toRuneArray()
    var i = 0
    while (i < runes.size) {
        let r = runes[i]
        if (r != r'&') {
            sb.append(r)
            i += 1
            continue
        }
        // 找 ';'
        var j = i + 1
        var found = false
        while (j < runes.size && j - i <= 12) {
            if (runes[j] == r';') {
                found = true
                break
            }
            j += 1
        }
        if (!found) {
            sb.append(r)
            i += 1
            continue
        }
        let name = runesToString(runes.slice(i + 1, j - i - 1))
        match (name) {
            case "amp" => sb.append("&")
            case "lt" => sb.append("<")
            case "gt" => sb.append(">")
            case "quot" => sb.append("\"")
            case "apos" => sb.append("'")
            case _ =>
                if (name.startsWith("#x") || name.startsWith("#X")) {
                    let hexv = parseHexInt(name[2..name.size])
                    if (hexv >= 0) {
                        sb.append(Rune(hexv))
                    } else {
                        sb.append("&${name};")
                    }
                } else if (name.startsWith("#")) {
                    if (let Some(v) <- parseIntSafe(name[1..name.size])) {
                        sb.append(Rune(v))
                    } else {
                        sb.append("&${name};")
                    }
                } else {
                    sb.append("&${name};")
                }
        }
        i = j + 1
    }
    return sb.toString()
}

func parseHexInt(s: String): Int64 {
    if (s.size == 0 || s.size > 8) {
        return -1
    }
    var v = 0
    for (r in s.toRuneArray()) {
        var d = -1
        if (r >= r'0' && r <= r'9') {
            d = Int64(UInt32(r) - UInt32(r'0'))
        } else if (r >= r'a' && r <= r'f') {
            d = Int64(UInt32(r) - UInt32(r'a')) + 10
        } else if (r >= r'A' && r <= r'F') {
            d = Int64(UInt32(r) - UInt32(r'A')) + 10
        }
        if (d < 0) {
            return -1
        }
        v = v * 16 + d
    }
    return v
}

func parseIntSafe(s: String): ?Int64 {
    if (s.size == 0 || s.size > 10) {
        return None
    }
    var v = 0
    for (r in s.toRuneArray()) {
        if (r < r'0' || r > r'9') {
            return None
        }
        v = v * 10 + Int64(UInt32(r) - UInt32(r'0'))
    }
    return Some(v)
}

// 服务不支持的字符（0-8, 11, 12, 14-31）→ 空格；保留 \t \n \r
func removeIncompatibleCharacters(s: String): String {
    let sb = StringBuilder()
    for (r in s.toRuneArray()) {
        let c = Int64(UInt32(r))
        if ((c >= 0 && c <= 8) || c == 11 || c == 12 || (c >= 14 && c <= 31)) {
            sb.append(' ')
        } else {
            sb.append(r)
        }
    }
    return sb.toString()
}

// ---- 文本按字节长度切分（对齐 split_text_by_byte_length） ----

// 在 text[0:limit] 内从右向左找 '\n'（优先）或 ' '；找不到返回 -1
func findLastNewlineOrSpaceWithinLimit(b: Array<UInt8>, limit: Int64): Int64 {
    var splitAt = -1
    var i = limit - 1
    while (i >= 0) {
        if (b[i] == 0x0Au8) {
            splitAt = i
            break
        }
        i -= 1
    }
    if (splitAt < 0) {
        i = limit - 1
        while (i >= 0) {
            if (b[i] == 0x20u8) {
                splitAt = i
                break
            }
            i -= 1
        }
    }
    return splitAt
}

// text[:limit] 内最大的合法 UTF-8 前缀边界（正向扫描字符边界）
func findSafeUtf8SplitPoint(b: Array<UInt8>, limit: Int64): Int64 {
    var i = 0
    var last = 0
    while (i < limit) {
        let lead = b[i]
        var seqLen = 1
        if (lead >= 0xF0u8) {
            seqLen = 4
        } else if (lead >= 0xE0u8) {
            seqLen = 3
        } else if (lead >= 0xC0u8) {
            seqLen = 2
        } else if (lead >= 0x80u8) {
            // 非法前导（输入串应来自合法 String，防御处理）
            seqLen = 1
        }
        if (i + seqLen > limit) {
            break
        }
        i += seqLen
        last = i
    }
    return last
}

// 回退切分点以避免拆开 XML 实体（如 &amp;）
func adjustSplitPointForXmlEntity(b: Array<UInt8>, splitAt: Int64): Int64 {
    var pos = splitAt
    while (pos > 0) {
        // 在 [0, pos) 找最后一个 '&'
        var amp = -1
        var i = pos - 1
        while (i >= 0) {
            if (b[i] == 0x26u8) { // '&'
                amp = i
                break
            }
            i -= 1
        }
        if (amp < 0) {
            break
        }
        // 在 (amp, pos) 找 ';'
        var semi = -1
        var j = amp + 1
        while (j < pos) {
            if (b[j] == 0x3Bu8) { // ';'
                semi = j
                break
            }
            j += 1
        }
        if (semi >= 0) {
            break // 实体已闭合
        }
        pos = amp
    }
    return pos
}

func stripAsciiBytes(b: Array<UInt8>): Array<UInt8> {
    var start = 0
    var end = b.size
    while (start < end && isAsciiWs(b[start])) {
        start += 1
    }
    while (end > start && isAsciiWs(b[end - 1])) {
        end -= 1
    }
    return byteSlice(b, start, end)
}

// 按最大字节数切分文本（优先换行/空格，保证 UTF-8 完整与实体不拆开）
public func splitTextByByteLength(text: String, byteLength: Int64): ArrayList<Array<UInt8>> {
    if (byteLength <= 0) {
        throw IllegalArgumentException("byte_length must be greater than 0")
    }
    let out = ArrayList<Array<UInt8>>()
    var rest = text.toArray()
    while (rest.size > byteLength) {
        var splitAt = findLastNewlineOrSpaceWithinLimit(rest, byteLength)
        if (splitAt < 0) {
            splitAt = findSafeUtf8SplitPoint(rest, byteLength)
        }
        splitAt = adjustSplitPointForXmlEntity(rest, splitAt)
        if (splitAt <= 0) {
            throw IllegalArgumentException(
                "Maximum byte length is too small or invalid text structure near '&' or invalid UTF-8")
        }
        let chunk = stripAsciiBytes(byteSlice(rest, 0, splitAt))
        if (chunk.size > 0) {
            out.add(chunk)
        }
        rest = byteSlice(rest, splitAt, rest.size)
    }
    let tail = stripAsciiBytes(rest)
    if (tail.size > 0) {
        out.add(tail)
    }
    return out
}

// ---- SSML 构造 ----

func mkSsml(voice: String, rate: String, volume: String, pitch: String, escapedText: String): String {
    "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>" +
        "<voice name='${voice}'>" +
        "<prosody pitch='${pitch}' rate='${rate}' volume='${volume}'>" +
        escapedText +
        "</prosody>" +
        "</voice>" +
        "</speak>"
}

func ssmlHeadersPlusData(requestId: String, timestamp: String, ssml: String): String {
    "X-RequestId:${requestId}\r\n" +
        "Content-Type:application/ssml+xml\r\n" +
        "X-Timestamp:${timestamp}Z\r\n" + // Microsoft Edge bug：多一个 Z
        "Path:ssml\r\n\r\n" +
        ssml
}

// ---- 合成配置与结果 ----

public class EdgeTtsConfig {
    public let voice: String
    public let rate: String
    public let volume: String
    public let pitch: String
    public let boundary: String // "WordBoundary" | "SentenceBoundary"
    public let proxy: Option<String> // HTTPS 代理（host:port）；对齐 Python tts.anti_risk_control.proxy

    public init(voice: String, rate!: String = "+0%", volume!: String = "+0%", pitch!: String = "+0Hz",
        boundary!: String = "SentenceBoundary", proxy!: Option<String> = None) {
        if (boundary != "WordBoundary" && boundary != "SentenceBoundary") {
            throw IllegalArgumentException("boundary must be WordBoundary or SentenceBoundary")
        }
        this.voice = voice
        this.rate = rate
        this.volume = volume
        this.pitch = pitch
        this.boundary = boundary
        this.proxy = proxy
    }
}

// boundary 事件（时间单位：100ns tick，已含跨分片偏移补偿）
public class BoundaryEvent {
    public let kind: String // WordBoundary | SentenceBoundary
    public let offset: Int64
    public let duration: Int64
    public let text: String

    public init(kind: String, offset: Int64, duration: Int64, text: String) {
        this.kind = kind
        this.offset = offset
        this.duration = duration
        this.text = text
    }
}

// 单次合成结果
public class SynthesisResult {
    public let audio: Array<UInt8> // 完整 MP3 字节流
    public let boundaries: ArrayList<BoundaryEvent>
    public let chunkCount: Int64

    public init(audio: Array<UInt8>, boundaries: ArrayList<BoundaryEvent>, chunkCount: Int64) {
        this.audio = audio
        this.boundaries = boundaries
        this.chunkCount = chunkCount
    }

    // 音频时长（秒）：CBR 48kbps 精确换算
    public func audioDurationSeconds(): Float64 {
        Float64(this.audio.size) * 8.0 / Float64(MP3_BITRATE_BPS)
    }

    // 生成 SRT
    public func toSrt(): String {
        let mk = SubMaker()
        for (b in this.boundaries) {
            mk.feed(b.kind, b.offset, b.duration, b.text)
        }
        return mk.getSrt()
    }
}

// 服务端帧解析异常
public class UnexpectedResponseException <: Exception {
    public init(msg: String) {
        super(msg)
    }
}

public class NoAudioReceivedException <: Exception {
    public init(msg: String) {
        super(msg)
    }
}

// 在 [start, end) 内按 \r\n 切行并解析 "Key:Value"（无冒号行忽略；末尾无终止符的行也解析）
func parseHeaderLines(b: Array<UInt8>, start: Int64, end: Int64): ArrayList<(String, String)> {
    let headers = ArrayList<(String, String)>()
    var lineStart = start
    var i = start
    while (i < end) {
        if (b[i] == 0x0Du8 && i + 1 < end && b[i + 1] == 0x0Au8) {
            parseHeaderLine(b, lineStart, i, headers)
            lineStart = i + 2
            i += 2
        } else {
            i += 1
        }
    }
    if (lineStart < end) {
        parseHeaderLine(b, lineStart, end, headers)
    }
    return headers
}

func parseHeaderLine(b: Array<UInt8>, start: Int64, end: Int64, out: ArrayList<(String, String)>): Unit {
    if (end <= start) {
        return
    }
    let lineStr = String.fromUtf8(byteSlice(b, start, end))
    match (lineStr.indexOf(":")) {
        case Some(colon) =>
            let k = lineStr[0..colon]
            let v = lineStr[colon + 1..lineStr.size]
            out.add((k, v))
        case None => ()
    }
}

// 文本帧头区：headers 在 [0, headerLength)，数据区从 headerLength+2 起
//（headerLength 由调用方传入 findDoubleCrlf+2，故数据区跳过了完整 \r\n\r\n）
func parseHeaderBlock(b: Array<UInt8>, headerLength: Int64): (ArrayList<(String, String)>, Array<UInt8>) {
    return (parseHeaderLines(b, 0, headerLength), byteSlice(b, headerLength + 2, b.size))
}

// 二进制帧头区：前 2 字节为大端头长 headerLength；头区实际位于 [2, headerLength+2)，
// 音频数据从 headerLength+2 起（与 Python data[header_length+2:] 一致）
func parseBinaryHeaderBlock(b: Array<UInt8>, headerLength: Int64): (ArrayList<(String, String)>, Array<UInt8>) {
    let headerEnd = if (headerLength + 2 > b.size) { b.size } else { headerLength + 2 }
    return (parseHeaderLines(b, 2, headerEnd), byteSlice(b, headerLength + 2, b.size))
}

func headerValue(headers: ArrayList<(String, String)>, key: String): ?String {
    for ((k, v) in headers) {
        if (k == key) {
            return Some(v)
        }
    }
    return None
}

/*
 * EdgeTtsClient：一次实例承载一份配置；synthesize 可多次调用（每分片独立连接）。
 */
public class EdgeTtsClient {
    private let config: EdgeTtsConfig
    private let logger: Logger
    private let rnd = Random(UInt64(DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()))
    private let rndLock = ReentrantMutex() // 并发段合成时保护 Random（连接ID碰撞防护）

    public init(config: EdgeTtsConfig, logger!: Logger = NoopLogger()) {
        this.config = config
        this.logger = logger
    }

    // 完整合成：内部按 4096 字节切分，逐分片建连，做 CBR 偏移补偿。
    // stdx WebSocket 被服务端指纹风控拒绝时，整体回退到 Python edge-tts
    //（fallback 原则：主实现 + 回退引擎，用户无感）。回退模式下无
    // boundary 事件（SRT 字幕时间戳不可用，见 README 已知边界）。
    public func synthesize(text: String): SynthesisResult {
        let useFallback = getVariable("PPC_EDGE_FORCE_FALLBACK") == Some("1")
        // --tts-backend builtin（PPC_EDGE_NO_FALLBACK=1）：只用原生 stdx 引擎，失败直接上抛（不回退）
        let noFallback = getVariable("PPC_EDGE_NO_FALLBACK") == Some("1")
        if (!useFallback) {
            try {
                return this.synthesizeNative(text)
            } catch (e: Exception) {
                if (noFallback) {
                    throw e
                }
                this.logger.warn("edge-tts native path failed (${e.message}), falling back to Python engine")
            }
        }
        if (noFallback && !useFallback) {
            throw NoAudioReceivedException("builtin engine failed and fallback disabled (tts-backend=builtin)")
        }
        return synthesizeViaPython(text, config: this.config, logger: this.logger)
    }

    private func synthesizeNative(text: String): SynthesisResult {
        let cleaned = removeIncompatibleCharacters(text)
        let texts = splitTextByByteLength(xmlEscape(cleaned), 4096)
        if (texts.size == 0) {
            throw NoAudioReceivedException("No text to synthesize")
        }
        let audioParts = ArrayList<Array<UInt8>>()
        let boundaries = ArrayList<BoundaryEvent>()
        var cumulativeAudioBytes: Int64 = 0
        for (i in 0..texts.size) {
            let chunk = texts[i]
            let (chunkAudio, chunkEvents, chunkAudioBytes) = this.streamOnceWithRetry(chunk)
            // 跨分片补偿：补偿 = 之前各分片的 CBR 时长（对齐 Python 的
            // turn.end 时序 —— 当前分片内的 boundary 解析发生在其补偿更新之前）
            let offsetCompensation = cumulativeAudioBytes * 8 * TICKS_PER_SECOND / MP3_BITRATE_BPS
            for (e in chunkEvents) {
                boundaries.add(BoundaryEvent(e.kind, e.offset + offsetCompensation, e.duration, e.text))
            }
            cumulativeAudioBytes += chunkAudioBytes
            audioParts.add(chunkAudio)
        }
        var total = Array<UInt8>(0, repeat: 0u8)
        for (p in audioParts) {
            total = total.concat(p)
        }
        if (total.size == 0) {
            throw NoAudioReceivedException("No audio was received. Please verify that your parameters are correct.")
        }
        return SynthesisResult(total, boundaries, texts.size)
    }

    // ---- Python edge-tts 回退引擎 ----

    // 回退脚本定位：环境变量 > 可执行文件伴生 scripts/ > 仓库开发路径
    private static func fallbackScriptPath(): ?String {
        match (getVariable("PPC_EDGE_FALLBACK_SCRIPT")) {
            case Some(p) =>
                if (exists(p)) {
                    return Some(p)
                }
            case None => ()
        }
        let cwd = getVariable("PPC_HOME") ?? "/home/z/my-project/ppc-cj"
        let candidate = "${cwd}/scripts/edge_fallback.py"
        if (exists(candidate)) {
            return Some(candidate)
        }
        return None
    }

    // Python 回退合成：整段文本一次合成（Python 侧自切块）；boundary 为空。
    public static func synthesizeViaPython(text: String, config!: EdgeTtsConfig, logger!: Logger = NoopLogger()): SynthesisResult {
        let script = fallbackScriptPath()
        if (script == None) {
            throw NoAudioReceivedException("native engine rejected and Python fallback script not found")
        }
        let py = getVariable("PPC_PYTHON") ?? "python3"
        let rnd = Random(UInt64(DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()))
        let token = pyRandToken(rnd)
        let textPath = "/tmp/ppc-edge-fb-${token}.txt"
        let outPath = "/tmp/ppc-edge-fb-${token}.mp3"
        try {
            let f = File.create(textPath)
            try {
                f.write(text.toArray())
            } finally {
                f.close()
            }
            let args = [
                script.getOrThrow(),
                "--voice", config.voice,
                "--rate", config.rate,
                "--volume", config.volume,
                "--pitch", config.pitch,
                "--text-file", textPath,
                "--out", outPath
            ]
            let r = runCatching {
                return executeWithOutput(py, args)
            }
            match (r) {
                case Ok((code, _, err)) =>
                    if (code != 0) {
                        logger.warn("python fallback exit ${code}: ${String.fromUtf8(err)}")
                        throw NoAudioReceivedException("python fallback failed: ${String.fromUtf8(err)}")
                    }
                case Err(e) =>
                    logger.warn("python fallback spawn failed: ${e.message}")
                    throw NoAudioReceivedException("python fallback spawn failed: ${e.message}")
            }
            if (!exists(outPath)) {
                throw NoAudioReceivedException("python fallback produced no output")
            }
            let audio = File.readFrom(outPath).toArray()
            if (audio.size == 0) {
                throw NoAudioReceivedException("python fallback produced empty audio")
            }
            logger.info("python fallback ok: ${audio.size} bytes")
            return SynthesisResult(audio, ArrayList<BoundaryEvent>(), 1)
        } finally {
            removeIfExists(textPath)
            removeIfExists(outPath)
        }
    }

    // 带重试的分片合成：连接类瞬时错误（风控/重置）退避后重试；
    // 403 指纹风控属确定性失败，不重试直接上抛触发 Python 回退
    private func streamOnceWithRetry(chunk: Array<UInt8>): (Array<UInt8>, ArrayList<BoundaryEvent>, Int64) {
        var lastErr: ?Exception = None
        for (attempt in 0..3) {
            try {
                return this.streamOnce(chunk)
            } catch (e: Exception) {
                if (e.message.contains("status code should be 101")) {
                    throw e
                }
                lastErr = Some(e)
                // 指数退避：1s / 2s
                var waitMs = 1000
                var w = attempt
                while (w > 0) {
                    waitMs *= 2
                    w -= 1
                }
                sleepMs(waitMs)
            }
        }
        throw lastErr.getOrThrow()
    }

    // 单分片全链路：建连 → speech.config → SSML → 收帧至 turn.end。
    // 返回 (音频字节, boundary 事件, 本分片音频字节数)
    private func streamOnce(chunk: Array<UInt8>): (Array<UInt8>, ArrayList<BoundaryEvent>, Int64) {
        let tls = TlsClientConfig()
        let builder = ClientBuilder().tlsConfig(tls).logger(this.logger)
        match (this.config.proxy) {
            case Some(p) => builder.httpsProxy(p) // 对齐 Python tts.anti_risk_control.proxy（IPv6 环境可用本地 IPv4 代理中转）
            case None => builder.noProxy()
        }
        let client = builder.build()
        try {
            return this.streamOnClient(client, chunk)
        } finally {
            client.close()
        }
    }

    private func streamOnClient(client: Client, chunk: Array<UInt8>): (Array<UInt8>, ArrayList<BoundaryEvent>, Int64) {
        let connectionId = synchronized(this.rndLock) { connectId(this.rnd) }
        let token = secMsGecFromTimestamp(currentUnixTimestamp())
        let wssUrl = "wss://${EDGE_BASE_URL}/edge/v1?TrustedClientToken=${DRM_TRUSTED_CLIENT_TOKEN}" +
            "&ConnectionId=${connectionId}" +
            "&Sec-MS-GEC=${token}" +
            "&Sec-MS-GEC-Version=${SEC_MS_GEC_VERSION}"
        let headers = HttpHeaders()
        headers.add("Pragma", "no-cache")
        headers.add("Cache-Control", "no-cache")
        headers.add("Origin", "chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold")
        headers.add("User-Agent", EDGE_USER_AGENT)
        headers.add("Accept-Language", "en-US,en;q=0.9")
        headers.add("Cookie", "muid=${synchronized(this.rndLock) { generateMuid(this.rnd) }};")

        let (ws, _) = WebSocket.upgradeFromClient(client, URL.parse(wssUrl), headers: headers)
        try {
            // speech.config
            let wordBoundary = this.config.boundary == "WordBoundary"
            let wd = if (wordBoundary) { "true" } else { "false" }
            let sq = if (wordBoundary) { "false" } else { "true" }
            let speechConfig = "X-Timestamp:${dateToString()}\r\n" +
                "Content-Type:application/json; charset=utf-8\r\n" +
                "Path:speech.config\r\n\r\n" +
                "{\"context\":{\"synthesis\":{\"audio\":{\"metadataoptions\":{" +
                "\"sentenceBoundaryEnabled\":\"${sq}\",\"wordBoundaryEnabled\":\"${wd}\"" +
                "}," +
                "\"outputFormat\":\"audio-24khz-48kbitrate-mono-mp3\"" +
                "}}}}\r\n"
            ws.write(WebSocketFrameType.TextWebFrame, speechConfig.toArray())

            // SSML
            let escapedText = String.fromUtf8(chunk)
            let ssml = mkSsml(this.config.voice, this.config.rate, this.config.volume, this.config.pitch, escapedText)
            let req = ssmlHeadersPlusData(connectionId, dateToString(), ssml)
            ws.write(WebSocketFrameType.TextWebFrame, req.toArray())

            // 收帧循环
            let audioParts = ArrayList<Array<UInt8>>()
            let events = ArrayList<BoundaryEvent>()
            var audioBytes: Int64 = 0
            var audioWasReceived = false
            while (true) {
                let frame = ws.read()
                let ftype = frame.frameType
                if (ftype == WebSocketFrameType.CloseWebFrame) {
                    break
                }
                if (ftype != WebSocketFrameType.TextWebFrame && ftype != WebSocketFrameType.BinaryWebFrame) {
                    continue // Ping/Pong 等控制帧
                }
                // 处理分段帧：拼接至 fin
                var payload = frame.payload
                while (frame.fin != true) {
                    let next = ws.read()
                    payload = payload.concat(next.payload)
                }
                if (ftype == WebSocketFrameType.TextWebFrame) {
                    let (headersList, data) = parseHeaderBlock(payload, findDoubleCrlf(payload) + 2)
                    match (headerValue(headersList, "Path")) {
                        case Some("audio.metadata") =>
                            this.parseMetadata(data, events)
                            continue
                        case Some("turn.end") =>
                            return (concatAll(audioParts), events, audioBytes)
                        case Some("response") | Some("turn.start") =>
                            continue
                        case _ =>
                            throw UnexpectedResponseException("Unknown path received")
                    }
                } else {
                    // 二进制音频帧
                    let seg = this.parseAudioMessage(payload)
                    match (seg) {
                        case None => continue // 流终止空帧
                        case Some(data) =>
                            audioWasReceived = true
                            audioBytes += data.size
                            audioParts.add(data)
                            continue
                    }
                }
            }
            if (!audioWasReceived) {
                throw NoAudioReceivedException("No audio was received. Please verify that your parameters are correct.")
            }
            return (concatAll(audioParts), events, audioBytes)
        } finally {
            ws.closeConn()
        }
    }

    // 二进制音频帧解析：2 字节大头头长 + 头区 + 数据
    private func parseAudioMessage(payload: Array<UInt8>): ?Array<UInt8> {
        if (payload.size < 2) {
            throw UnexpectedResponseException("We received a binary message, but it is missing the header length.")
        }
        let headerLength = (Int64(payload[0]) << 8) | Int64(payload[1])
        if (headerLength > payload.size) {
            throw UnexpectedResponseException("The header length is greater than the length of the data.")
        }
        let (headers, data) = parseBinaryHeaderBlock(payload, headerLength)
        match (headerValue(headers, "Path")) {
            case Some("audio") => ()
            case _ => throw UnexpectedResponseException("Received binary message, but the path is not audio.")
        }
        let contentType = headerValue(headers, "Content-Type")
        match (contentType) {
            case Some("audio/mpeg") =>
                if (data.size == 0) {
                    throw UnexpectedResponseException("Received binary message, but it is missing the audio data.")
                }
                return Some(data)
            case None =>
                if (data.size == 0) {
                    return None // 流终止帧
                }
                throw UnexpectedResponseException("Received binary message with no Content-Type, but with data.")
            case _ =>
                throw UnexpectedResponseException("Received binary message, but with an unexpected Content-Type.")
        }
    }

    // audio.metadata JSON → BoundaryEvent 列表（可能一条帧携带多个事件）
    private func parseMetadata(data: Array<UInt8>, out: ArrayList<BoundaryEvent>): Unit {
        let text = String.fromUtf8(data)
        let root = JsonValue.fromStr(text).asObject()
        match (root.get("Metadata")) {
            case Some(arr) =>
                let metaArr = arr.asArray()
                for (i in 0..metaArr.size()) {
                    match (metaArr.get(i)) {
                        case Some(item) =>
                            let obj = item.asObject()
                            let kind = getStr(obj, "Type")
                            if (kind == "WordBoundary" || kind == "SentenceBoundary") {
                                match (obj.get("Data")) {
                                    case Some(d) =>
                                        let dObj = d.asObject()
                                        let offset = getInt(dObj, "Offset")
                                        let duration = getInt(dObj, "Duration")
                                        let textObj = dObj.get("text").getOrThrow().asObject()
                                        let wordText = getStr(textObj, "Text")
                                        out.add(BoundaryEvent(kind, offset, duration, xmlUnescape(wordText)))
                                    case None => throw UnexpectedResponseException("Metadata Data missing")
                                }
                            } else if (kind != "SessionEnd") {
                                // 未知类型：与 Python 一致，首个有效 boundary 之前出现即报错
                                if (out.size == 0) {
                                    throw UnexpectedResponseException("Unknown metadata type: ${kind}")
                                }
                            }
                        case None => ()
                    }
                }
            case None => throw UnexpectedResponseException("No Metadata field")
        }
    }
}

func getStr(obj: JsonObject, key: String): String {
    match (obj.get(key)) {
        case Some(v) => v.asString().getValue()
        case None => throw UnexpectedResponseException("JSON field missing: ${key}")
    }
}

func getInt(obj: JsonObject, key: String): Int64 {
    match (obj.get(key)) {
        case Some(v) => v.asInt().getValue()
        case None => throw UnexpectedResponseException("JSON field missing: ${key}")
    }
}

// 找 \r\n\r\n 的位置；找不到返回整个长度（防御）
func findDoubleCrlf(b: Array<UInt8>): Int64 {
    var i = 0
    while (i + 3 < b.size) {
        if (b[i] == 0x0Du8 && b[i + 1] == 0x0Au8 && b[i + 2] == 0x0Du8 && b[i + 3] == 0x0Au8) {
            return i
        }
        i += 1
    }
    return b.size
}

func concatAll(parts: ArrayList<Array<UInt8>>): Array<UInt8> {
    var total = 0
    for (p in parts) {
        total += p.size
    }
    let out = Array<UInt8>(total, repeat: 0u8)
    var pos = 0
    for (p in parts) {
        for (i in 0..p.size) {
            out[pos] = p[i]
            pos += 1
        }
    }
    return out
}

// 当前 Unix 时间戳（秒，Float64）
public func currentUnixTimestamp(): Float64 {
    Float64(DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()) / 1000.0
}

// Rune 数组 → String
func runesToString(rs: Array<Rune>): String {
    let sb = StringBuilder()
    for (r in rs) {
        sb.append(r)
    }
    return sb.toString()
}

// 毫秒级休眠
func sleepMs(ms: Int64): Unit {
    sleep(Duration.millisecond * ms)
}

// 临时文件名随机后缀（回退引擎用，避免并发碰撞）
func pyRandToken(rnd: Random): String {
    let sb = StringBuilder()
    var i = 0
    while (i < 12) {
        let v = Int64(rnd.nextUInt64(36u64))
        if (v < 10) {
            sb.append(Rune(UInt32(r'0') + UInt32(v)))
        } else {
            sb.append(Rune(UInt32(r'a') + UInt32(v) - 10u32))
        }
        i += 1
    }
    return sb.toString()
}

// 存在则删除（回退引擎临时文件清理）
func removeIfExists(path: String): Unit {
    try {
        if (exists(path)) {
            remove(path, recursive: true)
        }
    } catch (_: Exception) {
        // 清理失败不影响主流程
    }
}
