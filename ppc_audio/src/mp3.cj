package ppc_audio

/*
 * 纯字节 MP3 帧探测 —— 对齐 Python: src/audio/mp3_probe.py（12.x W2-C）。
 *
 * 零解码获得时长/采样率/声道/帧参数；首选 Xing/Info 交叉校验，
 * 帧行走计数为「真实存在的帧数」唯一可靠来源。
 */

import std.collection.ArrayList
import std.fs.File

public const MAX_ID3V2_SIZE: Int64 = 64 * 1024 * 1024

// Layer III 每帧样本数（键 = 头部 version 位：3=MPEG1, 2=MPEG2, 0=MPEG2.5）
func samplesPerFrameL3(version: Int64): Int64 {
    if (version == 3) {
        return 1152
    }
    return 576
}

let BITRATES_MPEG1_L3 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]

let BITRATES_MPEG2_L3 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]

func sampleRatesOf(version: Int64): Array<Int64> {
    if (version == 3) {
        return [44100, 48000, 32000]
    }
    if (version == 2) {
        return [22050, 24000, 16000]
    }
    return [11025, 12000, 8000]
}

// 首帧（或代表帧）解码参数 —— 拼接路由的一致性判定依据
public class Mp3FrameParams {
    public let mpegVersion: Int64 // 3=MPEG1, 2=MPEG2, 0=MPEG2.5
    public let layer: Int64 // 固定 3 = Layer III
    public let sampleRate: Int64
    public let channels: Int64
    public let bitrateKbps: Int64
    public let samplesPerFrame: Int64

    init(mpegVersion: Int64, layer: Int64, sampleRate: Int64, channels: Int64,
        bitrateKbps: Int64, samplesPerFrame: Int64) {
        this.mpegVersion = mpegVersion
        this.layer = layer
        this.sampleRate = sampleRate
        this.channels = channels
        this.bitrateKbps = bitrateKbps
        this.samplesPerFrame = samplesPerFrame
    }

    // 拼接兼容性键：比特率允许逐帧变化，其余参数切换会爆音
    public func key(): (Int64, Int64, Int64, Int64) {
        return (this.mpegVersion, this.layer, this.sampleRate, this.channels)
    }
}

public class Mp3Probe {
    public let params: Mp3FrameParams
    public let durationMs: Float64
    public let frameCount: Int64
    public let audioStart: Int64 // 第一帧偏移（ID3v2 之后）
    public let audioEnd: Int64 // 最后一帧结束偏移（ID3v1 已剔除）
    public let method: String // xing | vbri | walk

    init(params: Mp3FrameParams, durationMs: Float64, frameCount: Int64, audioStart: Int64,
        audioEnd: Int64, method: String) {
        this.params = params
        this.durationMs = durationMs
        this.frameCount = frameCount
        this.audioStart = audioStart
        this.audioEnd = audioEnd
        this.method = method
    }
}

// 返回文件头 ID3v2 标签总字节数（无标签时为 0）
public func findId3v2Size(d: Array<UInt8>): Int64 {
    if (d.size >= 10 && d[0] == 0x49u8 && d[1] == 0x44u8 && d[2] == 0x33u8) { // "ID3"
        let sb = d[6]
        let ok = (sb & 0x80u8) == 0u8 && (d[7] & 0x80u8) == 0u8 && (d[8] & 0x80u8) == 0u8 && (d[9] & 0x80u8) == 0u8
        if (ok) {
            let total = 10 + ((Int64(sb) << 21) | (Int64(d[7]) << 14) | (Int64(d[8]) << 7) | Int64(d[9]))
            if (total <= MAX_ID3V2_SIZE) {
                return total
            }
        }
    }
    return 0
}

private func beU32at(d: Array<UInt8>, pos: Int64): UInt32 {
    (UInt32(d[pos]) << 24) | (UInt32(d[pos + 1]) << 16) | (UInt32(d[pos + 2]) << 8) | UInt32(d[pos + 3])
}

private func parseHeader(header: UInt32): ?Mp3FrameParams {
    let version = Int64((header >> 19) & 0x3u32)
    let layer = Int64((header >> 17) & 0x3u32)
    let bitrateIdx = Int64((header >> 12) & 0xFu32)
    let srIdx = Int64((header >> 10) & 0x3u32)
    let channels = if (((header >> 6) & 0x3u32) == 3u32) { 1 } else { 2 }

    if (version == 1 || layer != 1 || srIdx == 3 || bitrateIdx == 0 || bitrateIdx == 15) {
        return None // 保留位/非法组合
    }
    let bitrates = if (version == 3) { BITRATES_MPEG1_L3 } else { BITRATES_MPEG2_L3 }
    let bitrateKbps = bitrates[bitrateIdx]
    let sampleRate = sampleRatesOf(version)[srIdx]
    return Some(Mp3FrameParams(version, 3, sampleRate, channels, bitrateKbps, samplesPerFrameL3(version)))
}

// Layer III 统一公式：帧字节数 = samples/8 × bitrate/samplerate + padding
func frameLength(p: Mp3FrameParams, padding: Int64): Int64 {
    (p.samplesPerFrame / 8) * (p.bitrateKbps * 1000) / p.sampleRate + padding
}

private func headerAt(d: Array<UInt8>, pos: Int64): ?(UInt32, Mp3FrameParams) {
    if (pos + 4 > d.size) {
        return None
    }
    let header = beU32at(d, pos)
    if ((header & 0xFFE00000u32) != 0xFFE00000u32) {
        return None
    }
    match (parseHeader(header)) {
        case Some(p) => return Some((header, p))
        case None => return None
    }
}

// 在 [from, end) 内从左向右找 0xFF；找不到返回 -1
func findByte(d: Array<UInt8>, b: UInt8, from: Int64, end: Int64): Int64 {
    var i = from
    while (i < end) {
        if (d[i] == b) {
            return i
        }
        i += 1
    }
    return -1
}

// 在 [from, end) 内从右向左找 0xFF
func rfindByte(d: Array<UInt8>, b: UInt8, from: Int64, end: Int64): Int64 {
    var i = end - 1
    while (i >= from) {
        if (d[i] == b) {
            return i
        }
        i -= 1
    }
    return -1
}

// 线性行走帧头；容忍尾部垃圾/ID3v1（连续垃圾区 > 96 字节即就地结束）
private func walkFrames(d: Array<UInt8>, audioStart: Int64): (Array<Int64>, Int64) {
    let positions = ArrayList<Int64>()
    var pos = audioStart
    let n = d.size
    var end = audioStart
    while (pos < n) {
        let got = headerAt(d, pos)
        match (got) {
            case None =>
                let nxt = findByte(d, 0xFFu8, pos + 1, n)
                if (nxt < 0 || nxt - pos > 96) {
                    break
                }
                pos = nxt
                continue
            case Some(hp) =>
                let (header, p) = hp
                let padding = Int64((header >> 9) & 1u32)
                let size = frameLength(p, padding)
                if (size < 4 || pos + size > n) {
                    break
                }
                positions.add(pos)
                pos += size
                end = pos
        }
    }
    return (positions.toArray(), end)
}

// 在第一帧中查找 Xing/Info（或 VBRI），返回 (帧数, 字节数)
private func xingInfo(d: Array<UInt8>, firstPos: Int64, frameSize: Int64): (?Int64, ?Int64) {
    let regionEnd = if (firstPos + frameSize > d.size) { d.size } else { firstPos + frameSize }
    // 找 "Xing" / "Info"（4 字节魔数）
    let xingIdx = findAscii(d, "Xing", firstPos, regionEnd)
    var idx = xingIdx
    if (idx < 0) {
        idx = findAscii(d, "Info", firstPos, regionEnd)
    }
    if (idx >= 0 && idx < 256) {
        if (idx + 16 > regionEnd) {
            return (None, None)
        }
        let flags = beU32at(d, idx + 4)
        var frames: ?Int64 = None
        var bytes: ?Int64 = None
        if ((flags & 0x1u32) != 0u32) {
            frames = Some(Int64(beU32at(d, idx + 8)))
        }
        if ((flags & 0x2u32) != 0u32) {
            bytes = Some(Int64(beU32at(d, idx + 12)))
        }
        return (frames, bytes)
    }
    let vbriIdx = findAscii(d, "VBRI", firstPos, regionEnd)
    if (vbriIdx >= 0 && vbriIdx < 64) {
        if (vbriIdx + 18 > regionEnd) {
            return (None, None)
        }
        let frames = Int64(beU32at(d, vbriIdx + 14))
        if (frames > 0) {
            return (Some(frames), None)
        }
        return (None, None)
    }
    return (None, None)
}

// 找 ASCII 子串（仅用于 4 字节魔数）
func findAscii(d: Array<UInt8>, needle: String, from: Int64, end: Int64): Int64 {
    let nd = needle.toArray()
    var i = from
    while (i + 4 <= end) {
        if (d[i] == nd[0] && d[i + 1] == nd[1] && d[i + 2] == nd[2] && d[i + 3] == nd[3]) {
            return i
        }
        i += 1
    }
    return -1
}

// 探测 MP3 字节流；非 MP3/损坏返回 None
public func probeMp3(d: Array<UInt8>): ?Mp3Probe {
    if (d.size < 16) {
        return None
    }
    var audioStart = findId3v2Size(d)
    var first = headerAt(d, audioStart)
    var firstMissing = true
    match (first) {
        case Some(_) => firstMissing = false
        case None => ()
    }
    if (firstMissing) {
        // 有些文件带垃圾前导：在前 2KB 内找首个有效帧头
        var found = -1
        var scan = audioStart
        while (found < 0) {
            let nxt = findByte(d, 0xFFu8, scan, d.size)
            if (nxt < 0 || nxt - audioStart > 2048) {
                return None
            }
            match (headerAt(d, nxt)) {
                case Some(_) =>
                    found = nxt
                    break
                case None => ()
            }
            scan = nxt + 1
        }
        audioStart = found
        first = headerAt(d, audioStart)
        match (first) {
            case None => return None
            case Some(_) => ()
        }
    }
    let (header, params) = first.getOrThrow()
    let padding = Int64((header >> 9) & 1u32)
    let firstSize = frameLength(params, padding)

    let (positions, audioEnd) = walkFrames(d, audioStart)
    let frameCount = positions.size
    if (frameCount == 0) {
        return None
    }
    let durationMs = Float64(frameCount * params.samplesPerFrame) * 1000.0 / Float64(params.sampleRate)

    var method = "walk"
    let (xingFramesOpt, _) = xingInfo(d, audioStart, if (firstSize > 96) { firstSize } else { 96 })
    match (xingFramesOpt) {
        case Some(xf) =>
            let diff = if (xf > frameCount) { xf - frameCount } else { frameCount - xf }
            let tol = if (2 > frameCount * 2 / 100) { 2 } else { frameCount * 2 / 100 }
            if (diff <= tol) {
                method = "xing"
            }
        case None => ()
    }
    return Some(Mp3Probe(params, durationMs, frameCount, audioStart, audioEnd, method))
}

// 从文件读取并探测
public func probeMp3File(path: String): ?Mp3Probe {
    return probeMp3(File.readFrom(path))
}
