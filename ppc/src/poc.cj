package ppc

/*
 * M0 PoC 验证运行器（p0-1：Edge TTS 联网全链路）。
 * 主命令体系见 commands.cj；此文件保留 G0 闸门的联网验证入口。
 */

import std.collection.ArrayList
import std.fs.File
import std.fs.Directory
import std.fs.exists
import std.fs.removeIfExists
import std.env.getVariable
import std.env.getWorkingDirectory
import ppc_engines.*

// 仓库根定位（fallback 链）：PPC_ROOT 环境变量 → cwd 逐级向上找 cjpm.toml+testdata
// （cjpm test 在工作区根执行；移植到任意路径均可运行，对齐计划 F-2）
func POC_OUT_DIR(): String {
    if (let Some(v) <- getVariable("PPC_ROOT")) {
        if (v.size > 0) {
            return "${v}/poc-out"
        }
    }
    var dir = getWorkingDirectory().toString()
    var i = 0
    while (i < 8) {
        if (exists("${dir}/cjpm.toml") && exists("${dir}/testdata")) {
            return "${dir}/poc-out"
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
    return "${dir}/poc-out"
}


// P0-1：3 段真实中文文本合成可播放 MP3，SRT 时间戳与音频时长对齐（≤50ms）
func runP01(): Int64 {
    let texts = [
        "你好，世界。这是仓颉重写版本的第一次真实语音合成测试。",
        "仓颉语言的原生并发模型，将承载整条有声书批量生产管线。",
        "第六章的夜晚，风穿过松林，带来远处溪水的声音，少年提着灯走向山谷深处。",
    ]
    let outDir = "${POC_OUT_DIR()}/p0-1"
    if (!exists(outDir)) {
        Directory.create(outDir, recursive: true)
    }
    let client = EdgeTtsClient(EdgeTtsConfig("zh-CN-XiaoxiaoNeural"))
    var allOk = true
    var report = ArrayList<String>()
    for (i in 0..texts.size) {
        let t0 = currentUnixTimestamp()
        let result = client.synthesize(texts[i])
        let elapsed = currentUnixTimestamp() - t0
        let mp3Path = "${outDir}/seg${i + 1}.mp3"
        removeIfExists(mp3Path)
        let f = File.create(mp3Path)
        try {
            f.write(result.audio)
        } finally {
            f.close()
        }
        let srt = result.toSrt()
        let srtPath = "${outDir}/seg${i + 1}.srt"
        removeIfExists(srtPath)
        let sf = File.create(srtPath)
        try {
            sf.write(srt.toArray())
        } finally {
            sf.close()
        }
        // 时长对齐校验（CBR 48kbps 精确换算）
        let audioSec = result.audioDurationSeconds()
        let lastEndSec = Float64(lastSrtEndUs(srt)) / 1000000.0
        let deltaMs = (audioSec - lastEndSec) * 1000.0
        let ok = result.audio.size > 0 && deltaMs >= -50.0 && deltaMs <= 50.0
        if (!ok) {
            allOk = false
        }
        let line = "seg${i + 1}: bytes=${result.audio.size} boundaries=${result.boundaries.size} " +
            "audioSec=${audioSec} srtEndSec=${lastEndSec} deltaMs=${deltaMs} elapsed=${elapsed}s " +
            "=> ${if (ok) { "PASS" } else { "FAIL" }}"
        println("P0-1 ${line}")
        report.add(line)
    }
    let rc = if (allOk) { 0 } else { 1 }
    writeP01Report(report, rc)
    println("P0-1: ${if (allOk) { "PASS" } else { "FAIL" }} (3 segments, MP3 playable, SRT aligned <= 50ms)")
    return rc
}

func writeP01Report(lines: ArrayList<String>, rc: Int64): Unit {
    if (!exists(POC_OUT_DIR())) {
        Directory.create(POC_OUT_DIR(), recursive: true)
    }
    let path = "${POC_OUT_DIR()}/p0-1-result.txt"
    removeIfExists(path)
    let f = File.create(path)
    try {
        let sb = StringBuilder()
        sb.append("P0-1 Edge TTS WebSocket full-chain verification\n")
        sb.append("exit=${rc}\n")
        for (l in lines) {
            sb.append(l)
            sb.append("\n")
        }
        f.write(sb.toString().toArray())
    } finally {
        f.close()
    }
}

// 从 SRT 文本取最后一条字幕的结束时间（µs）
func lastSrtEndUs(srt: String): Int64 {
    var lastUs = 0
    let blocks = srt.split("\n\n")
    for (bi in 0..blocks.size) {
        let block = blocks[bi]
        let lines = block.split("\n")
        for (li in 0..lines.size) {
            if (lines[li].contains("-->")) {
                let parts = lines[li].split("-->")
                if (parts.size == 2) {
                    lastUs = srtTimestampToUs(parts[1].trimAscii())
                }
            }
        }
    }
    return lastUs
}

// "HH:MM:SS,mmm" → µs
func srtTimestampToUs(ts: String): Int64 {
    let parts = ts.split(":")
    if (parts.size != 3) {
        return 0
    }
    let secPart = parts[2].split(",")
    let ms = if (secPart.size == 2) { parseIntOr(secPart[1], 0) } else { 0 }
    return (parseIntOr(parts[0], 0) * 3600 + parseIntOr(parts[1], 0) * 60 +
        parseIntOr(secPart[0], 0)) * 1000000 + ms * 1000
}

func parseIntOr(s: String, dft: Int64): Int64 {
    var v = 0
    var any = false
    for (r in s.toRuneArray()) {
        if (r < r'0' || r > r'9') {
            return dft
        }
        v = v * 10 + Int64(UInt32(r) - UInt32(r'0'))
        any = true
    }
    if (!any) {
        return dft
    }
    return v
}

