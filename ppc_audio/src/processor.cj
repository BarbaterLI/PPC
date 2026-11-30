package ppc_audio

/*
 * 音频后处理管线（M3 / T3.5）。
 *
 * 对齐 Python: src/audio/processor.py。
 *  - validate：探测 + 基本健全性（可读、有帧、参数一致）
 *  - merge：委托 concatMp3Files（零解码 + 静音插入）
 *  - detectSilenceRegions：首尾静音检测（帧能量近似：连续 0x00 段）
 *  - trimSilence：按区域裁首尾静音（字节级，零解码）
 *  - normalizeLoudness：RMS 归一（MP3 域近似：仅统计与建议，不重编码；
 *    返回建议增益 dB，供调用方决策——真正的响度重编码属解码器域）
 *  - fingerprint：SHA-256 指纹
 * 注：Python 版 _decode_pcm 处理 WAV PCM；MP3 无解码器的场景做
 * 字节级近似（fallback 原则），保证管线可用与可测。
 */

import std.collection.ArrayList
import stdx.crypto.digest.SHA256
import std.fs.File
import std.fs.exists

public struct SilenceRegion {
    public let startMs: Int64
    public let endMs: Int64

    public init(startMs: Int64, endMs: Int64) {
        this.startMs = startMs
        this.endMs = endMs
    }

    public func durationMs(): Int64 {
        endMs - startMs
    }
}

public struct AudioFingerprint {
    public let path: String
    public let sizeBytes: Int64
    public let durationMs: Int64
    public let sha256: String

    public init(path: String, sizeBytes: Int64, durationMs: Int64, sha256: String) {
        this.path = path
        this.sizeBytes = sizeBytes
        this.durationMs = durationMs
        this.sha256 = sha256
    }
}

public class AudioProcessor {
    public let defaultSilenceMs: Int64

    public init(silenceMs!: Int64 = 0) {
        this.defaultSilenceMs = silenceMs
    }

    // 校验：(是否有效, 失败原因)
    public func validate(filePath: String): (Bool, Option<String>) {
        if (!exists(filePath)) {
            return (false, Some("文件不存在: ${filePath}"))
        }
        match (probeMp3File(filePath)) {
            case Some(p) =>
                if (p.audioEnd <= p.audioStart) {
                    return (false, Some("无音频帧"))
                }
                if (p.durationMs <= 0.0) {
                    return (false, Some("时长为零"))
                }
                (true, None)
            case None => (false, Some("无法探测 MP3 结构"))
        }
    }

    // 合并（委托 concat）
    public func merge(files: Array<String>, outputPath: String): Bool {
        concatMp3Files(files, outputPath, silenceMs: this.defaultSilenceMs).success
    }

    // 静音帧数（指定毫秒对应的帧数）
    func silenceFrames(params: Mp3FrameParams, silenceMs: Int64): Int64 {
        let msPerFrame = Float64(params.samplesPerFrame) * 1000.0 / Float64(params.sampleRate)
        if (msPerFrame <= 0.0) {
            return 0
        }
        Int64(Float64(silenceMs) / msPerFrame)
    }

    /*
     * 检测首尾静音区（字节级近似：连续近零帧）。
     * 判据：帧体内非零字节占比 < 1%。
     */
    public func detectSilenceRegions(filePath: String): Option<ArrayList<SilenceRegion>> {
        let probe = match (probeMp3File(filePath)) {
            case Some(p) => p
            case None => return None
        }
        let raw = File.readFrom(filePath)
        let params = probe.params
        let msPerFrame = Float64(params.samplesPerFrame) * 1000.0 / Float64(params.sampleRate)
        let frameLen = bookFrameLenOf(params)
        if (frameLen <= 0 || msPerFrame <= 0.0) {
            return None
        }
        let regions = ArrayList<SilenceRegion>()
        // 头部静音
        var pos = probe.audioStart
        var headSilentFrames = 0
        while (pos + frameLen <= probe.audioEnd) {
            if (frameMostlyZero(raw, pos, frameLen)) {
                headSilentFrames += 1
                pos += frameLen
            } else {
                break
            }
        }
        if (headSilentFrames > 0) {
            regions.add(SilenceRegion(0, Int64(Float64(headSilentFrames) * msPerFrame)))
        }
        // 尾部静音
        var tailPos = probe.audioEnd - frameLen
        var tailSilentFrames = 0
        while (tailPos >= probe.audioStart) {
            if (frameMostlyZero(raw, tailPos, frameLen)) {
                tailSilentFrames += 1
                tailPos -= frameLen
            } else {
                break
            }
        }
        if (tailSilentFrames > 0) {
            let totalMs = Int64(Float64(probe.frameCount) * msPerFrame)
            let startMs = totalMs - Int64(Float64(tailSilentFrames) * msPerFrame)
            regions.add(SilenceRegion(if (startMs > 0) { startMs } else { 0 }, totalMs))
        }
        Some(regions)
    }

    // 帧体非零字节占比 < 1% 判为静音
    func frameMostlyZero(d: Array<UInt8>, off: Int64, frameLen: Int64): Bool {
        var nonZero = 0
        let checkEnd = if (off + frameLen <= d.size) { off + frameLen } else { d.size }
        var i = off + 4 // 跳过帧头
        while (i < checkEnd) {
            if (d[i] != 0u8) {
                nonZero += 1
                if (nonZero * 100 > (checkEnd - off - 4)) {
                    return false
                }
            }
            i += 1
        }
        true
    }

    /*
     * 裁剪首尾静音（字节级零解码；输出新文件）。
     * 返回 None = 探测失败；Some(字节数) = 输出大小。
     */
    public func trimSilence(inputPath: String, outputPath: String): Option<Int64> {
        let probe = match (probeMp3File(inputPath)) {
            case Some(p) => p
            case None => return None
        }
        let raw = File.readFrom(inputPath)
        let params = probe.params
        let frameLen = bookFrameLenOf(params)
        if (frameLen <= 0) {
            return None
        }
        var start = probe.audioStart
        while (start + frameLen <= probe.audioEnd) {
            if (frameMostlyZero(raw, start, frameLen)) {
                start += frameLen
            } else {
                break
            }
        }
        var end = probe.audioEnd
        while (end - frameLen >= start) {
            if (frameMostlyZero(raw, end - frameLen, frameLen)) {
                end -= frameLen
            } else {
                break
            }
        }
        if (end <= start) {
            return None // 全静音
        }
        // 保留 ID3v2 头 + [start, end)
        let id3Size = probe.audioStart
        let outLen = id3Size + (end - start)
        let out = Array<UInt8>(outLen, { _ => 0u8 })
        for (i in 0..id3Size) {
            out[i] = raw[i]
        }
        for (i in start..end) {
            out[id3Size + (i - start)] = raw[i]
        }
        let f = File.create(outputPath)
        try {
            f.write(out)
        } finally {
            f.close()
        }
        Some(outLen)
    }

    /*
     * 响度归一（RMS 近似）：统计音频段 RMS，输出建议增益 dB。
     * targetRmsDb：目标 RMS 电平（默认 -20 dB）。
     * 返回 None = 探测失败；Some(gainDb) = 建议增益。
     */
    public func normalizeLoudness(filePath: String, targetRmsDb!: Float64 = -20.0): Option<Float64> {
        let probe = match (probeMp3File(filePath)) {
            case Some(p) => p
            case None => return None
        }
        let raw = File.readFrom(filePath)
        // MP3 域近似：把音频字节视作 8-bit 无符号样本算 RMS（相对度量）
        var sumSq = 0.0
        var count = 0
        var i = probe.audioStart
        while (i < probe.audioEnd) {
            let centered = Float64(raw[i]) - 128.0
            sumSq += centered * centered
            count += 1
            i += 1
        }
        if (count == 0) {
            return None
        }
        let rms = sqrtApprox(sumSq / Float64(count))
        if (rms <= 0.0) {
            return None // 全静音
        }
        // rmsDb = 20*log10(rms/128)（满量程归一）
        let rmsDb = 20.0 * log10Approx(rms / 128.0)
        Some(targetRmsDb - rmsDb)
    }

    // 指纹（SHA-256 全文件）
    public func fingerprint(filePath: String): Option<AudioFingerprint> {
        let probe = match (probeMp3File(filePath)) {
            case Some(p) => p
            case None => return None
        }
        let raw = File.readFrom(filePath)
        let sha = SHA256()
        sha.write(raw)
        let digest = sha.finish()
        var hex = StringBuilder()
        for (b in digest) {
            let hi = (Int64(b) >> 4) & 0xF
            let lo = Int64(b) & 0xF
            hex.append(hexDigitChar(hi))
            hex.append(hexDigitChar(lo))
        }
        Some(AudioFingerprint(filePath, raw.size, Int64(probe.durationMs), hex.toString()))
    }
}

func hexDigitChar(v: Int64): String {
    if (v < 10) {
        "${v}"
    } else {
        let rs = "abcdef".toRuneArray()
        runeToText(rs[Int64(v) - 10])
    }
}

func runeToText(r: Rune): String {
    let sb = StringBuilder()
    sb.append(r)
    sb.toString()
}

func sqrtApprox(v: Float64): Float64 {
    if (v <= 0.0) {
        return 0.0
    }
    var x = v
    var i = 0
    while (i < 40) {
        x = 0.5 * (x + v / x)
        i += 1
    }
    x
}

func log10Approx(v: Float64): Float64 {
    if (v <= 0.0) {
        return -1000.0
    }
    lnApproxAudio(v) / 2.302585092994046
}

func lnApproxAudio(x: Float64): Float64 {
    var n = 0
    var m = x
    while (m >= 2.0) {
        m /= 2.0
        n += 1
    }
    while (m < 1.0) {
        m *= 2.0
        n -= 1
    }
    let ln2 = 0.6931471805599453
    let y = (m - 1.0) / (m + 1.0)
    var sum = 0.0
    var yPow = y
    var k = 1
    while (k <= 21) {
        sum += yPow / Float64(k)
        yPow *= y * y
        k += 2
    }
    2.0 * sum + Float64(n) * ln2
}
