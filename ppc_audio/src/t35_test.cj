package ppc_audio

/*
 * T3.5 测试：mp3_cut 帧对齐切分 / mp3_book 章节书签 / processor 管线。
 * 语料：testdata/mp3 黄金文件（与 Python 对拍产物）。
 */

import std.collection.ArrayList
import std.env.getWorkingDirectory
import std.fs.File
import std.fs.exists
import std.fs.removeIfExists
import std.unittest.*
import std.unittest.testmacro

func audioAssert(cond: Bool, msg: String): Unit {
    if (!cond) {
        throw IllegalArgumentException("断言失败: ${msg}")
    }
}

// 与 mp3_test.cj 相同的语料定位（向上找 testdata）
func MP3BASE_CUT(): String {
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
    "${dir}/testdata/mp3"
}

func readSeg(name: String): Array<UInt8> {
    File.readFrom("${MP3BASE_CUT()}/${name}")
}

// ============================ mp3_cut ============================

@Test
func testCutTicksToBytes(): Unit {
    let probe = probeMp3(readSeg("py_out_s1_0.mp3"))
    match (probe) {
        case Some(p) =>
            let bps = p.params.bitrateKbps * 1000 / 8
            let t = ticksToBytes(TICKS_PER_SECOND, p.params)
            audioAssert(t == bps, "1 秒 tick → 每秒字节: ${t} vs ${bps}")
        case None => audioAssert(false, "探测失败")
    }
}

@Test
func testCutFrameOffsetsWalk(): Unit {
    let walked = frameOffsets(readSeg("py_out_s1_0.mp3"))
    match (walked) {
        case Some((positions, audioStart, audioEnd, params)) =>
            audioAssert(positions.size >= 2, "帧数 ≥2: ${positions.size}")
            audioAssert(positions[0] == audioStart, "首帧 = audioStart")
            audioAssert(audioEnd > audioStart, "audioEnd 边界")
            // 帧偏移严格递增
            for (i in 1..positions.size) {
                audioAssert(positions[i] > positions[i - 1], "帧偏移递增")
            }
            audioAssert(params.sampleRate > 0, "参数可用")
        case None => audioAssert(false, "应可行走")
    }
}

@Test
func testCutByTicksHalves(): Unit {
    // 黄金语料是"少量真实帧 + xing 名义值"的构造文件（实际仅 7 帧），
    // 切分测试用自造纯帧流：先探 s1 参数，再生成静音帧序列
    let s1p = probeMp3(readSeg("s1_1.mp3"))
    match (s1p) {
        case Some(sp) =>
            let params = sp.params
            let frameLen = bookFrameLenOf(params)
            let msPerFrame = Float64(params.samplesPerFrame) * 1000.0 / Float64(params.sampleRate)
            // 约 100 帧（≈20.8ms/帧）
            let data = silentFramesForMs(params, Int64(msPerFrame * 100.0) + 1)
            let walked = frameOffsets(data)
            match (walked) {
                case Some((ps, _, _, _)) =>
                    audioAssert(ps.size >= 95 && ps.size <= 101, "自造流帧数: ${ps.size}")
                    // 中点切分
                    let totalTicks = TICKS_PER_SECOND * params.samplesPerFrame * ps.size / params.sampleRate
                    let cut = [0, totalTicks / 2]
                    match (cutByTicks(data, cut)) {
                        case Some(pieces) =>
                            audioAssert(pieces.size == 2, "两片: ${pieces.size}")
                            audioAssert(pieces[0].size > 0 && pieces[1].size > 0, "两片非空")
                            // 字节守恒（吸附差 ≤1 帧）
                            let delta = pieces[0].size + pieces[1].size - data.size
                            audioAssert(delta >= -frameLen * 2 && delta <= frameLen * 2,
                                "字节守恒: delta=${delta}")
                            // 两片均可再探测
                            match (probeMp3(pieces[1])) {
                                case Some(_) => ()
                                case None => audioAssert(false, "第 1 片应可探测")
                            }
                        case None => audioAssert(false, "应可切分")
                    }
                case None => audioAssert(false, "自造流应可行走")
            }
        case None => audioAssert(false, "s1_1 探测失败")
    }
}


@Test
func testCutByTicksInvalidInput(): Unit {
    audioAssert(cutByTicks(readSeg("py_out_s1_0.mp3"), Array<Int64>(0, { _ => 0 })).isNone(),
        "空切点 None")
    // 切点超界 → None
    let data = readSeg("py_out_s1_0.mp3")
    let probe = probeMp3(data)
    match (probe) {
        case Some(p) =>
            let far = [0, Int64(p.durationMs * 10000.0) * 100]
            audioAssert(cutByTicks(data, far).isNone(), "超界切点 None")
        case None => ()
    }
}

// ============================ mp3_book ============================

@Test
func testBookSynchsafe(): Unit {
    let v = synchsafe(330384)
    audioAssert(v.size == 4, "4 字节")
    // 330384 = (20<<14)|(21<<7)|16 → [0x00, 0x14, 0x15, 0x10]
    audioAssert(v[0] == 0x00u8 && v[1] == 0x14u8 && v[2] == 0x15u8 && v[3] == 0x10u8,
        "分解: ${v[0]} ${v[1]} ${v[2]} ${v[3]}")
}

@Test
func testBookCstr(): Unit {
    let s = cstr("ch0")
    audioAssert(s.size == 4, "含 NUL: ${s.size}")
    audioAssert(s[3] == 0u8, "NUL 终结")
}

@Test
func testBookChapterTagStructure(): Unit {
    let chapters = ArrayList<(String, Int64, Int64)>()
    chapters.add(("第一章", 0, 1000))
    chapters.add(("第二章", 1000, 2500))
    var meta = BookMeta()
    meta.title = "测试书"
    meta.artist = "PPC"
    let tag = buildChapterTag(chapters, Some(meta))
    audioAssert(tag.size > 100, "标签非空: ${tag.size}")
    audioAssert(tag[0] == 0x49u8 && tag[1] == 0x44u8 && tag[2] == 0x33u8, "ID3 头")
    audioAssert(tag[3] == 0x04u8, "v2.4")
    // synchsafe 大小 = tag.size - 10
    let bodySize = (Int64(tag[6]) << 21) | (Int64(tag[7]) << 14) | (Int64(tag[8]) << 7) | Int64(tag[9])
    audioAssert(bodySize == tag.size - 10, "synchsafe 大小一致: ${bodySize} vs ${tag.size - 10}")
    // 含 CTOC + 2×CHAP（帧名为 ASCII；中文标题用 UTF-8 字节序列搜索）
    let tagText = bytesToTextForSearch(tag)
    audioAssert(tagText.contains("CTOC"), "CTOC 帧")
    audioAssert(countOccurrences(tagText, "CHAP") == 2, "两个 CHAP")
    audioAssert(containsBytes(tag, "测试书".toArray()), "标题文本(UTF-8)")
}

func bytesToTextForSearch(d: Array<UInt8>): String {
    // 仅用于测试内的 ASCII 帧名搜索（UTF-8 部分容错）
    let sb = StringBuilder()
    var i = 0
    while (i < d.size) {
        if (d[i] >= 0x20u8 && d[i] < 0x7Fu8) {
            sb.append(runeOf(d[i]))
        } else {
            sb.append(r'.')
        }
        i += 1
    }
    // 中文文本是 UTF-8 多字节，会变 '.'——标题验证用字节序列
    sb.toString()
}

func runeOf(b: UInt8): Rune {
    Rune(UInt32(b))
}

func countOccurrences(hay: String, needle: String): Int64 {
    var count = 0
    var idx = 0
    let hr = hay.toRuneArray()
    let nr = needle.toRuneArray()
    while (idx + nr.size <= hr.size) {
        var ok = true
        for (k in 0..nr.size) {
            if (hr[idx + k] != nr[k]) {
                ok = false
                break
            }
        }
        if (ok) {
            count += 1
            idx += nr.size
        } else {
            idx += 1
        }
    }
    count
}

@Test
func testBookMergeChapters(): Unit {
    let base = MP3BASE_CUT()
    let chapters = ArrayList<BookChapter>()
    chapters.add(BookChapter("第一章", "${base}/s1_1.mp3"))
    chapters.add(BookChapter("第二章", "${base}/s1_2.mp3"))
    let outPath = "/tmp/ppc-cj-book-test.mp3"
    removeIfExists(outPath)
    let result = mergeChaptersToBook(chapters, outPath)
    audioAssert(result.success, "合并成功: ${result.degradedReason ?? ""}")
    audioAssert(result.chapterCount == 2, "章节数: ${result.chapterCount}")
    audioAssert(result.durationSeconds > 0.0, "时长: ${result.durationSeconds}")
    // 输出可探测
    match (probeMp3File(outPath)) {
        case Some(p) =>
            audioAssert(p.durationMs > 0.0, "输出可探测: ${p.durationMs}")
        case None => audioAssert(false, "输出应可探测")
    }
    // 输出含 ID3 头（章节标签）
    let out = File.readFrom(outPath)
    audioAssert(out[0] == 0x49u8 && out[1] == 0x44u8 && out[2] == 0x33u8, "输出带 ID3")
    // 输出大小 ≥ 两章音频之和（Xing 帧 + 标签 + 剥离的源 Xing ≈ 相抵）
    let s1 = File.readFrom("${base}/s1_1.mp3")
    let s2 = File.readFrom("${base}/s1_2.mp3")
    audioAssert(out.size + 8192 > s1.size + s2.size, "输出大小合理: ${out.size}")
}

@Test
func testBookMergeEmptyInput(): Unit {
    let chapters = ArrayList<BookChapter>()
    let result = mergeChaptersToBook(chapters, "/tmp/ppc-cj-book-empty.mp3")
    audioAssert(!result.success, "空输入失败")
    match (result.degradedReason) {
        case Some(r) => audioAssert(r == "no-input", "降级原因: ${r}")
        case None => audioAssert(false, "应有降级原因")
    }
}

// ============================ processor ============================

@Test
func testProcessorValidate(): Unit {
    let p = AudioProcessor()
    let (ok, err) = p.validate("${MP3BASE_CUT()}/py_out_s1_0.mp3")
    audioAssert(ok, "有效文件: ${err ?? ""}")
    let (bad, why) = p.validate("${MP3BASE_CUT()}/不存在.mp3")
    audioAssert(!bad, "不存在文件无效")
    match (why) {
        case Some(_) => ()
        case None => audioAssert(false, "应有原因")
    }
}

@Test
func testProcessorMerge(): Unit {
    let p = AudioProcessor()
    let out = "/tmp/ppc-cj-proc-merge.mp3"
    removeIfExists(out)
    let ok = p.merge(["${MP3BASE_CUT()}/s1_1.mp3", "${MP3BASE_CUT()}/s1_2.mp3"], out)
    audioAssert(ok, "合并成功")
    audioAssert(exists(out), "输出存在")
}

@Test
func testProcessorSilenceAndTrim(): Unit {
    let p = AudioProcessor()
    let regions = p.detectSilenceRegions("${MP3BASE_CUT()}/py_out_s1_0.mp3")
    match (regions) {
        case Some(rs) =>
            // 黄金语料首段可能无静音（前导静音极短）——只验证结构
            for (r in rs) {
                audioAssert(r.endMs >= r.startMs, "区域有序")
            }
        case None => audioAssert(false, "应可检测")
    }
    // 裁剪不破坏文件（可再探测）
    let out = "/tmp/ppc-cj-proc-trim.mp3"
    removeIfExists(out)
    match (p.trimSilence("${MP3BASE_CUT()}/py_out_s1_0.mp3", out)) {
        case Some(sz) =>
            audioAssert(sz > 0, "输出非空: ${sz}")
            match (probeMp3File(out)) {
                case Some(probe) => audioAssert(probe.durationMs > 0.0, "裁剪后可探测")
                case None => audioAssert(false, "裁剪后应可探测")
            }
        case None => audioAssert(false, "应可裁剪")
    }
}

@Test
func testProcessorNormalizeAndFingerprint(): Unit {
    let p = AudioProcessor()
    match (p.normalizeLoudness("${MP3BASE_CUT()}/py_out_s1_0.mp3")) {
        case Some(gain) =>
            audioAssert(gain > -50.0 && gain < 50.0, "建议增益合理: ${gain}")
        case None => audioAssert(false, "应可分析")
    }
    match (p.fingerprint("${MP3BASE_CUT()}/py_out_s1_0.mp3")) {
        case Some(fp) =>
            audioAssert(fp.sha256.size == 64, "SHA-256 hex: ${fp.sha256.size}")
            audioAssert(fp.sizeBytes > 0 && fp.durationMs > 0, "元数据")
            // 稳定性
            match (p.fingerprint("${MP3BASE_CUT()}/py_out_s1_0.mp3")) {
                case Some(fp2) => audioAssert(fp2.sha256 == fp.sha256, "指纹稳定")
                case None => ()
            }
        case None => audioAssert(false, "应可指纹")
    }
}

// 字节序列包含（UTF-8 文本搜索）
func containsBytes(hay: Array<UInt8>, needle: Array<UInt8>): Bool {
    if (needle.size == 0 || hay.size < needle.size) {
        return false
    }
    var i = 0
    while (i + needle.size <= hay.size) {
        var ok = true
        for (k in 0..needle.size) {
            if (hay[i + k] != needle[k]) {
                ok = false
                break
            }
        }
        if (ok) {
            return true
        }
        i += 1
    }
    false
}
