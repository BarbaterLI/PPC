package ppc_audio

import std.collection.ArrayList
import std.fs.File
import std.unittest.*
import std.unittest.testmacro
import stdx.crypto.digest.SHA256
import std.env.getVariable
import std.env.getWorkingDirectory
import std.fs.exists

/*
 * P0-5 回归：MP3 帧级零解码合并。
 * 黄金值由 Python 参照实现（src/audio/mp3_probe.py + mp3_concat.py）生成，
 * 覆盖 5 组码率/采样率/声道组合 ×（无静音 / 100ms 段间静音）。
 */

// 仓库根定位（fallback 链）：PPC_ROOT 环境变量 → cwd 逐级向上找 cjpm.toml+testdata
// （cjpm test 在工作区根执行；移植到任意路径均可运行，对齐计划 F-2）
func MP3BASE(): String {
    if (let Some(v) <- getVariable("PPC_ROOT")) {
        if (v.size > 0) {
            return "${v}/testdata/mp3"
        }
    }
    var dir = getWorkingDirectory().toString()
    var i = 0
    while (i < 8) {
        if (exists("${dir}/cjpm.toml") && exists("${dir}/testdata")) {
            return "${dir}/testdata/mp3"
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
    return "${dir}/testdata/mp3"
}

func sha256Hex(data: Array<UInt8>): String {
    let h = SHA256()
    h.write(data)
    return toHexLower(h.finish())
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

func fmtN(v: Float64, digits: Int64): String {
    var x = v
    var neg = false
    if (x < 0.0) {
        neg = true
        x = -x
    }
    var scale = 1.0
    var k = 0
    while (k < digits) {
        scale *= 10.0
        k += 1
    }
    let scaled = x * scale + 0.5
    let scaleI = Int64(scale)
    var ip = Int64(scaled / scale)
    var frac = Int64(scaled) - ip * scaleI
    if (frac >= scaleI) {
        ip += 1
        frac -= scaleI
    }
    var fs = "${frac}"
    while (fs.size < digits) {
        fs = "0${fs}"
    }
    let head = if (neg && (ip > 0 || frac > 0)) { "-${ip}" } else { "${ip}" }
    if (digits == 0) {
        return head
    }
    return "${head}.${fs}"
}

func parseI(s: String): Int64 {
    var v = 0
    for (r in s.toRuneArray()) {
        if (r < r'0' || r > r'9') {
            return -1
        }
        v = v * 10 + Int64(UInt32(r) - UInt32(r'0'))
    }
    return v
}

@Test
func testProbeAndConcatGolden(): Unit {
    let golden = String.fromUtf8(File.readFrom("${MP3BASE()}/golden.txt"))
    var probeChecks = 0
    var silenceChecks = 0
    var concatChecks = 0
    for (ln in golden.split("\n")) {
        if (ln.size == 0) {
            continue
        }
        let parts = ln.split("|")
        if (parts[0] == "probe") {
            // probe|file|duration_ms|frame_count|audio_start|audio_end|method|ver|sr|ch|br|spf
            match (probeMp3File("${MP3BASE()}/${parts[1]}")) {
                case Some(p) =>
                    @Assert(fmtN(p.durationMs, 3), parts[2])
                    @Assert(p.frameCount, parseI(parts[3]))
                    @Assert(p.audioStart, parseI(parts[4]))
                    @Assert(p.audioEnd, parseI(parts[5]))
                    @Assert(p.method, parts[6])
                    @Assert(p.params.mpegVersion, parseI(parts[7]))
                    @Assert(p.params.sampleRate, parseI(parts[8]))
                    @Assert(p.params.channels, parseI(parts[9]))
                    @Assert(p.params.bitrateKbps, parseI(parts[10]))
                    @Assert(p.params.samplesPerFrame, parseI(parts[11]))
                    probeChecks += 1
                case None => @Assert(false, true)
            }
        } else if (parts[0] == "silence") {
            // silence|set|ms|len|sha256
            let p = probeMp3File("${MP3BASE()}/${parts[1]}_1.mp3").getOrThrow()
            let gap = silentFramesForMs(p.params, parseI(parts[2]))
            @Assert(gap.size, parseI(parts[3]))
            if (gap.size > 0) {
                @Assert(sha256Hex(gap), parts[4])
            } else {
                @Assert(parts[4], "empty")
            }
            silenceChecks += 1
        } else if (parts[0] == "concat") {
            // concat|set|ms|duration|file_count|sha256
            let s = parts[1]
            let ms = parseI(parts[2])
            let files = ["${MP3BASE()}/${s}_1.mp3", "${MP3BASE()}/${s}_2.mp3", "${MP3BASE()}/${s}_3.mp3"]
            let outPath = "/tmp/ppc_cj_concat_${s}_${ms}.mp3"
            let r = concatMp3Files(files, outPath, silenceMs: ms)
            @Assert(r.success, true)
            @Assert(fmtN(r.durationSeconds, 6), parts[3])
            @Assert(r.fileCount, parseI(parts[4]))
            let outBytes = File.readFrom(outPath)
            @Assert(sha256Hex(outBytes), parts[5])
            concatChecks += 1
        }
    }
    // 5 组 × 3 文件探测 + 10 静音帧 + 10 拼接
    @Assert(probeChecks, 15)
    @Assert(silenceChecks, 10)
    @Assert(concatChecks, 10)
}

@Test
func testConcatRejectsMismatchedParams(): Unit {
    // 24kHz 单声道 与 44.1kHz 立体声 混拼 → degraded: params-mismatch
    let files = ["${MP3BASE()}/s1_1.mp3", "${MP3BASE()}/s2_1.mp3"]
    let r = concatMp3Files(files, "/tmp/ppc_cj_mismatch.mp3")
    @Assert(r.success, false)
    @Assert(r.degradedReason.getOrThrow(), "params-mismatch")
}

@Test
func testConcatEmptyInput(): Unit {
    let r = concatMp3Files(Array<String>(0, repeat: ""), "/tmp/ppc_cj_none.mp3")
    @Assert(r.success, false)
    @Assert(r.degradedReason.getOrThrow(), "no-input")
}

@Test
func testConcatOutputIsPlayableMp3(): Unit {
    // 输出仍是标准 MP3：可用自身探测器复核
    let files = ["${MP3BASE()}/s3_1.mp3", "${MP3BASE()}/s3_2.mp3", "${MP3BASE()}/s3_3.mp3"]
    let outPath = "/tmp/ppc_cj_playable.mp3"
    let r = concatMp3Files(files, outPath, silenceMs: 100)
    @Assert(r.success, true)
    match (probeMp3File(outPath)) {
        case Some(p) =>
            // 3 段 × ~2s + 静音 ≈ 6.4s
            @Assert(p.durationMs > 5500.0, true)
            @Assert(p.durationMs < 7000.0, true)
            @Assert(p.params.sampleRate, 48000)
            @Assert(p.params.channels, 2)
        case None => @Assert(false, true)
    }
}
