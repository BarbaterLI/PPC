package ppc_audio

/*
 * 零解码 MP3 帧拼接 —— 对齐 Python: src/audio/mp3_concat.py（12.x W2-D）。
 *
 * 同参数 MP3 的拼接降为一次字节流拷贝：
 *  - 逐文件 probeMp3 校验帧参数一致，不一致即拒绝（调用方回退解码路径）
 *  - 首个文件保留其 ID3v2 标签，后续文件跳过 ID3v2、剔除 ID3v1
 *  - 段间静音用「合法空帧」（part2_3_length=0 → 解码器输出零样本）填充
 */

import std.collection.ArrayList
import std.fs.File
import std.fs.removeIfExists
import std.math.floor

public class ConcatResult {
    public let success: Bool
    public let outputPath: ?String
    public let error: ?String
    public let durationSeconds: Float64
    public let fileCount: Int64
    public let degradedReason: ?String

    init(success: Bool, outputPath: ?String, error: ?String, durationSeconds: Float64,
        fileCount: Int64, degradedReason: ?String) {
        this.success = success
        this.outputPath = outputPath
        this.error = error
        this.durationSeconds = durationSeconds
        this.fileCount = fileCount
        this.degradedReason = degradedReason
    }
}

// 构造指定参数的 MP3 静音帧头（无 CRC）
private func headerBytes(p: Mp3FrameParams, bitrateKbps: Int64, padding: Int64): Array<UInt8> {
    let versionBits = UInt32(p.mpegVersion & 0x3)
    let layerBits = 0x1u32 // Layer III
    let brTableMpeg1 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
    let brTableMpeg2 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
    let table = if (p.mpegVersion == 3) { brTableMpeg1 } else { brTableMpeg2 }
    var bitrateIdx = -1
    for (i in 0..table.size) {
        if (table[i] == bitrateKbps) {
            bitrateIdx = i
            break
        }
    }
    if (bitrateIdx < 0) {
        return Array<UInt8>(0, repeat: 0u8) // 无法用表内 CBR 表达
    }
    let srIdx = match (p.sampleRate) {
        case 44100 => 0
        case 48000 => 1
        case 32000 => 2
        case 22050 => 0
        case 24000 => 1
        case 16000 => 2
        case 11025 => 0
        case 12000 => 1
        case 8000 => 2
        case _ => 0
    }
    let channelMode = if (p.channels == 1) { 0x3u32 } else { 0x0u32 }
    let header = (0x7FFu32 << 21) | (versionBits << 19) | (layerBits << 17) | (0x1u32 << 16) |
        (UInt32(bitrateIdx) << 12) | (UInt32(srIdx) << 10) | (UInt32(padding) << 9) |
        (0x0u32 << 8) | (channelMode << 6)
    return [UInt8((header >> 24) & 0xFFu32), UInt8((header >> 16) & 0xFFu32), UInt8((header >> 8) & 0xFFu32), UInt8(header & 0xFFu32)]
}

// 帧长（不含 padding）
private func frameLenOf(p: Mp3FrameParams): Int64 {
    (p.samplesPerFrame / 8) * (p.bitrateKbps * 1000) / p.sampleRate
}

// Python round()（半偶）到 Int64
func roundHalfEven(v: Float64): Int64 {
    let f = floor(v)
    let frac = v - f
    if (frac > 0.5) {
        return Int64(f) + 1
    }
    if (frac < 0.5) {
        return Int64(f)
    }
    // 恰为 .5：取偶
    let i = Int64(f)
    if (i % 2 != 0) {
        return i + 1
    }
    return i
}

// 生成代表静音的合法空帧序列（约 silenceMs，误差 < 1 帧）
public func silentFramesForMs(p: Mp3FrameParams, silenceMs: Int64): Array<UInt8> {
    let empty: Array<UInt8> = Array<UInt8>(0, repeat: 0u8)
    if (silenceMs <= 0) {
        return empty
    }
    let hdr = headerBytes(p, p.bitrateKbps, 0)
    if (hdr.size == 0) {
        return empty
    }
    let msPerFrame = Float64(p.samplesPerFrame) * 1000.0 / Float64(p.sampleRate)
    let nFrames = roundHalfEven(Float64(silenceMs) / msPerFrame)
    let n = if (nFrames < 1) { 1 } else { nFrames }
    let frameLen = (p.samplesPerFrame / 8) * (p.bitrateKbps * 1000) / p.sampleRate
    if (frameLen < 4) {
        return empty
    }
    let one = Array<UInt8>(frameLen, repeat: 0u8)
    one[0] = hdr[0]
    one[1] = hdr[1]
    one[2] = hdr[2]
    one[3] = hdr[3]
    let out = Array<UInt8>(frameLen * n, repeat: 0u8)
    var f = 0
    while (f < n) {
        var i = 0
        while (i < frameLen) {
            out[f * frameLen + i] = one[i]
            i += 1
        }
        f += 1
    }
    return out
}

// 读取音频帧区（首个文件保留 ID3v2，其余跳过；截到 audio_end）
private func audioBytes(path: String, probe: Mp3Probe, keepId3!: Bool = false): ?Array<UInt8> {
    let data: ?Array<UInt8> = try {
        Some(File.readFrom(path))
    } catch (e: Exception) {
        None
    }
    match (data) {
        case None => return None
        case Some(d) =>
            return audioBytesOf(d, probe, keepId3)
    }
}

private func audioBytesOf(data: Array<UInt8>, probe: Mp3Probe, keepId3: Bool): ?Array<UInt8> {
    let start = if (keepId3) {
        let tagSize = findId3v2Size(data)
        if (tagSize > 0) { 0 } else { probe.audioStart }
    } else {
        probe.audioStart
    }
    let n = if (probe.audioEnd > data.size) { data.size } else { probe.audioEnd }
    let out = Array<UInt8>(n - start, repeat: 0u8)
    var i = start
    while (i < n) {
        out[i - start] = data[i]
        i += 1
    }
    return Some(out)
}

// 零解码拼接 MP3；任一段不可探测/参数不一致 → degraded（success=false）
public func concatMp3Files(audioFiles: Array<String>, outputPath: String, silenceMs!: Int64 = 0): ConcatResult {
    // 过滤存在且非空的文件
    let files = ArrayList<String>()
    for (f in audioFiles) {
        let st: ?Int64 = try {
            Some(File.readFrom(f).size)
        } catch (e: Exception) {
            None
        }
        match (st) {
            case Some(d) =>
                if (d > 0) {
                    files.add(f)
                }
            case None => ()
        }
    }
    if (files.size == 0) {
        return ConcatResult(false, None, Some("没有有效的音频文件"), 0.0, 0, Some("no-input"))
    }
    let probes = ArrayList<Mp3Probe>()
    for (f in files) {
        match (probeMp3File(f)) {
            case Some(p) => probes.add(p)
            case None =>
                let name = lastPathSegment(f)
                return ConcatResult(false, None, None, 0.0, 0, Some("unprobeable:${name}"))
        }
    }
    let key0 = probes[0].params.key()
    for (p in probes) {
        if (p.params.key() != key0) {
            return ConcatResult(false, None, None, 0.0, 0, Some("params-mismatch"))
        }
    }
    let params = probes[0].params
    if (params.bitrateKbps <= 0) {
        return ConcatResult(false, None, None, 0.0, 0, Some("no-bitrate"))
    }
    // 拼接
    let out = ArrayList<UInt8>()
    var totalSamples: Int64 = 0
    for (idx in 0..files.size) {
        if (idx > 0 && silenceMs > 0) {
            let gap = silentFramesForMs(params, silenceMs)
            if (gap.size == 0) {
                return ConcatResult(false, None, None, 0.0, 0, Some("silent-gen-failed"))
            }
            for (b in gap) {
                out.add(b)
            }
            totalSamples += (gap.size / frameLenOf(params)) * params.samplesPerFrame
        }
        match (audioBytes(files[idx], probes[idx], keepId3: idx == 0)) {
            case Some(seg) =>
                for (b in seg) {
                    out.add(b)
                }
                totalSamples += probes[idx].frameCount * params.samplesPerFrame
            case None =>
                let name = lastPathSegment(files[idx])
                return ConcatResult(false, None, None, 0.0, 0, Some("read-fail:${name}"))
        }
    }
    // 写出（覆盖已有文件，对齐 Python open("wb") 截断语义）
    removeIfExists(outputPath)
    let of = File.create(outputPath)
    try {
        of.write(out.toArray())
    } finally {
        of.close()
    }
    let duration = Float64(totalSamples) / Float64(params.sampleRate)
    return ConcatResult(true, Some(outputPath), None, duration, files.size, None)
}

func lastPathSegment(p: String): String {
    match (p.lastIndexOf("/")) {
        case Some(i) => p[i + 1..p.size]
        case None => p
    }
}
