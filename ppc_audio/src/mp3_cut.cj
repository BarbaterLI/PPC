package ppc_audio

/*
 * MP3 帧对齐切分（M3 / T3.5）。
 *
 * 对齐 Python: src/audio/mp3_cut.py。
 *  - ticksToBytes：100ns tick → 近似字节偏移
 *  - frameOffsets：行走帧头保留每帧绝对偏移
 *  - cutByTicks：按起点 tick 切片，切点吸附最近帧边界（偏差 ≤ 半帧）
 * 返回 None = 无法可靠切分（调用方回退逐片段合成，fallback 原则）。
 */

import std.convert.Parsable
import std.collection.ArrayList

// 服务端 metadata 使用 100ns tick
public const TICKS_PER_SECOND: Int64 = 10000000

// tick → 该音频流中的近似字节偏移（未做帧对齐）
public func ticksToBytes(ticks: Int64, params: Mp3FrameParams): Int64 {
    let bytesPerSecond = params.bitrateKbps * 1000 / 8
    ticks * bytesPerSecond / TICKS_PER_SECOND
}

// 帧行走结果：(帧起始偏移列表, audio_start, audio_end, params)
public func frameOffsets(d: Array<UInt8>): Option<(ArrayList<Int64>, Int64, Int64, Mp3FrameParams)> {
    let probe = match (probeMp3(d)) {
        case Some(p) => p
        case None => return None
    }
    let params = probe.params
    let positions = ArrayList<Int64>()
    var pos = probe.audioStart
    let n = d.size
    while (pos < n) {
        if (pos + 4 > n) {
            break
        }
        let header = readU32Be(d, pos)
        if ((header & 0xFFE00000u32) != 0xFFE00000u32) {
            // 与 probe 一致：容忍 ≤96 字节的垃圾，否则结束
            match (findByteFrom(d, 0xFFu8, pos + 1)) {
                case Some(nxt) =>
                    if (nxt - pos > 96) {
                        break
                    }
                    pos = nxt
                    continue
                case None => break
            }
        }
        let padding = Int64((header >> 9) & 0x1u32)
        let size = frameLength(params, padding)
        if (size < 4 || pos + size > n) {
            break
        }
        positions.add(pos)
        pos += size
    }
    if (positions.size == 0) {
        return None
    }
    Some((positions, probe.audioStart, pos, params))
}

func readU32Be(d: Array<UInt8>, off: Int64): UInt32 {
    (UInt32(d[off]) << 24) | (UInt32(d[off + 1]) << 16) | (UInt32(d[off + 2]) << 8) | UInt32(d[off + 3])
}

func findByteFrom(d: Array<UInt8>, b: UInt8, from: Int64): Option<Int64> {
    var i = from
    while (i < d.size) {
        if (d[i] == b) {
            return Some(i)
        }
        i += 1
    }
    None
}

/*
 * 把一段 MP3 按 cutTicks（各片段起点 tick）切成 N 片。
 * cutTicks 须升序、首元素视为 0（第 0 片从文件头开始，保留 ID3v2）。
 * 切点吸附最近帧边界；不可靠切分返回 None。
 */
public func cutByTicks(d: Array<UInt8>, cutTicks: Array<Int64>): Option<ArrayList<Array<UInt8>>> {
    if (cutTicks.size == 0) {
        return None
    }
    let walked = match (frameOffsets(d)) {
        case Some(w) => w
        case None => return None
    }
    let (positions, _, audioEnd, params) = walked
    if (positions.size < 2) {
        return None
    }
    let samplesPerFrame = if (params.samplesPerFrame > 0) { params.samplesPerFrame } else { 576 }
    let sampleRate = if (params.sampleRate > 0) { params.sampleRate } else { 24000 }
    let ticksPerFrame = TICKS_PER_SECOND * samplesPerFrame / sampleRate
    if (ticksPerFrame <= 0) {
        return None
    }
    // 切点 → 帧下标（四舍五入最近帧起点），首片强制从文件头
    let frameBounds = ArrayList<Int64>()
    frameBounds.add(0)
    for (i in 1..cutTicks.size) {
        let tick = cutTicks[i]
        if (tick < 0) {
            return None
        }
        let frameIdx = roundHalfEven(Float64(tick) / Float64(ticksPerFrame))
        if (frameIdx < 0 || frameIdx >= positions.size) {
            return None // 切点在音频之外
        }
        frameBounds.add(positions[frameIdx])
    }
    frameBounds.add(audioEnd)
    // 严格升序且每片至少一帧
    for (i in 1..frameBounds.size) {
        if (frameBounds[i] <= frameBounds[i - 1]) {
            return None
        }
    }
    let pieces = ArrayList<Array<UInt8>>()
    for (i in 0..(frameBounds.size - 1)) {
        var startV = frameBounds[i]
        if (i == 0) {
            startV = 0 // 第 0 片从 0 开始（带 ID3v2）
        }
        let start = startV // 不可变副本（lambda 捕获）
        let end = frameBounds[i + 1]
        let piece = Array<UInt8>(end - start, { j => d[start + j] })
        pieces.add(piece)
    }
    Some(pieces)
}

// 按时间毫秒切分（便捷封装：ms → tick）
public func cutByMs(d: Array<UInt8>, cutMs: Array<Int64>): Option<ArrayList<Array<UInt8>>> {
    let ticks = Array<Int64>(cutMs.size, { i => cutMs[i] * 10000 })
    cutByTicks(d, ticks)
}
