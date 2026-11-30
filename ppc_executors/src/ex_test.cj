package ppc_executors

/*
 * T3.6 测试：执行器端到端（G3 门核心验收）。
 *  - mock 合成器（静音 MP3 帧 + 边界）离线验证 txt → mp3 + srt
 *  - 断点续传：中断后重跑不重复合成
 *  - 失败隔离：失败任务进隔离期
 *  - 章节切分 / 批处理 / 合并器
 */

import std.collection.ArrayList
import std.env.getWorkingDirectory
import std.fs.File
import std.fs.Directory
import std.fs.exists
import std.fs.removeIfExists
import std.unittest.*
import std.unittest.testmacro
import ppc_audio.silentFramesForMs
import ppc_audio.probeMp3
import ppc_reliability.RetryPolicy

func exAssert(cond: Bool, msg: String): Unit {
    if (!cond) {
        throw IllegalArgumentException("断言失败: ${msg}")
    }
}

// 测试用帧参数（对齐黄金 s1：MPEG2/24000/1ch/64kbps/576）
let MOCK_PARAMS = probeMp3(File.readFrom(findTestBase() + "/testdata/mp3/s1_1.mp3")).getOrThrow().params

// ============================ mock 合成器 ============================

// 合成调用计数器（class 引用供 lambda 捕获）
class SynthCounter {
    public var calls: Int64 = 0
    public var failFirstN: Int64 = 0 // 前 N 次抛异常（重试测试）
}

// mock：静音 MP3 帧 + 每句一条边界
func makeMockSynth(counter: SynthCounter): SynthFunc {
    return { text: String =>
        counter.calls += 1
        if (counter.failFirstN > 0) {
            counter.failFirstN -= 1
            throw IllegalArgumentException("NetworkException: mock 暂时失败")
        }
        // 静音帧（约 = 文本时长；每字 60ms 近似）
        let approxMs = Int64(text.toRuneArray().size) * 60
        let audio = silentFramesForMs(MOCK_PARAMS, approxMs)
        let boundaries = ArrayList<(String, Int64, Int64, String)>()
        // 按句切边界
        var offset = 0
        for (sent in splitSentencesMock(text)) {
            let dur = Int64(sent.toRuneArray().size) * 60 * 10000 // 100ns
            boundaries.add(("WordBoundary", offset, dur, sent))
            offset += dur
        }
        SegmentSynth(audio, boundaries)
    }
}

func findTestBase(): String {
    var dir = getWorkingDirectory().toString()
    var i = 0
    while (i < 8) {
        if (exists("${dir}/cjpm.toml") && exists("${dir}/testdata")) {
            return dir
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
    dir
}

func splitSentencesMock(text: String): ArrayList<String> {
    let out = ArrayList<String>()
    var sb = StringBuilder()
    for (r in text.toRuneArray()) {
        sb.append(r)
        if (r == r'。' || r == r'！' || r == r'？') {
            out.add(sb.toString())
            sb = StringBuilder()
        }
    }
    if (sb.toString().size > 0) {
        out.add(sb.toString())
    }
    out
}

func ensureDirSafe(path: String): Unit {
    if (!exists(path)) {
        Directory.create(path, recursive: true)
    }
}

func writeText(path: String, text: String): Unit {
    removeIfExists(path)
    let f = File.create(path)
    try {
        f.write(text.toArray())
    } finally {
        f.close()
    }
}

// ============================ 端到端 ============================

@Test
func testExecutorEndToEnd(): Unit {
    let cpDir = "/tmp/ppc-cj-ex-e2e-cp"
    ensureDirSafe(cpDir)
    removeIfExists("${cpDir}/checkpoint.json")
    let counter = SynthCounter()
    let cfg = ExecutorConfig()
    cfg.segmentMaxLength = 60
    cfg.maxRetries = 2
    cfg.retryBaseDelayMs = 10.0
    let cpData = CheckpointData(cpDir)
    let ex = TTSExecutor(makeMockSynth(counter), config: cfg, checkpoint: cpData)
    // 输入：多段中文
    var sb = StringBuilder()
    for (i in 0..12) {
        sb.append("第${i}段测试文本。这里是用于端到端验证的中文句子，包含标点与停顿。")
    }
    let input = "/tmp/ppc-cj-ex-e2e.txt"
    let output = "/tmp/ppc-cj-ex-e2e.mp3"
    writeText(input, sb.toString())
    removeIfExists(output)
    let r = ex.execute(input, output)
    exAssert(r.success, "转换成功: ${r.error ?? ""}")
    exAssert(exists(output), "MP3 输出存在")
    exAssert(exists("/tmp/ppc-cj-ex-e2e.srt"), "SRT 输出存在")
    // 音频可探测（有效 MP3）
    match (probeMp3(File.readFrom(output))) {
        case Some(p) => exAssert(p.durationMs > 0.0, "输出可探测: ${p.durationMs}")
        case None => exAssert(false, "输出应为有效 MP3")
    }
    // SRT 内容
    let srt = String.fromUtf8(File.readFrom("/tmp/ppc-cj-ex-e2e.srt"))
    exAssert(srt.contains("-->"), "SRT 时间轴")
    exAssert(srt.contains("第0段测试文本"), "SRT 文本内容")
    // checkpoint 标记完成
    let taskId = makeTaskId(input, cfg.voice)
    exAssert(cpData.isCompleted(taskId), "checkpoint 完成")
    // 重跑：断点续传 → 不再合成（counter 不变）
    let callsBefore = counter.calls
    let r2 = ex.execute(input, output)
    exAssert(r2.success, "重跑成功")
    exAssert(counter.calls == callsBefore, "重跑不重复合成: ${counter.calls} vs ${callsBefore}")
    let (total, completed, _, _) = cpData.stats()
    exAssert(total == 1 && completed == 1, "checkpoint 统计")
}

@Test
func testExecutorRetryThenSuccess(): Unit {
    let cpDir = "/tmp/ppc-cj-ex-retry-cp"
    ensureDirSafe(cpDir)
    removeIfExists("${cpDir}/checkpoint.json")
    let counter = SynthCounter()
    counter.failFirstN = 1 // 首段首试失败 → 重试成功
    let cfg = ExecutorConfig()
    cfg.segmentMaxLength = 200
    cfg.maxRetries = 2
    cfg.retryBaseDelayMs = 5.0
    let ex = TTSExecutor(makeMockSynth(counter), config: cfg, checkpoint: CheckpointData(cpDir))
    let input = "/tmp/ppc-cj-ex-retry.txt"
    let output = "/tmp/ppc-cj-ex-retry.mp3"
    writeText(input, "重试验证文本。第一次尝试会失败，随后重试成功。")
    removeIfExists(output)
    let r = ex.execute(input, output)
    exAssert(r.success, "重试后成功: ${r.error ?? ""}")
    exAssert(exists(output), "输出存在")
}

@Test
func testExecutorQuarantineOnTotalFailure(): Unit {
    let cpDir = "/tmp/ppc-cj-ex-quar-cp"
    ensureDirSafe(cpDir)
    removeIfExists("${cpDir}/checkpoint.json")
    let counter = SynthCounter()
    counter.failFirstN = 999999 // 恒失败
    let cfg = ExecutorConfig()
    cfg.segmentMaxLength = 200
    cfg.maxRetries = 1
    cfg.retryBaseDelayMs = 5.0
    cfg.quarantineDelaySec = 60.0
    let ex = TTSExecutor(makeMockSynth(counter), config: cfg, checkpoint: CheckpointData(cpDir))
    let input = "/tmp/ppc-cj-ex-quar.txt"
    let output = "/tmp/ppc-cj-ex-quar.mp3"
    writeText(input, "恒定失败文本。")
    removeIfExists(output)
    let r = ex.execute(input, output)
    exAssert(!r.success, "最终失败")
    // 隔离生效：再跑 → QUARANTINED
    let r2 = ex.execute(input, output)
    exAssert(!r2.success, "隔离期内失败")
    exAssert(r2.errorCode == Some("QUARANTINED"), "隔离错误码: ${r2.errorCode ?? ""}")
    let st = ex.quarantine.stats()
    exAssert(st.active == 1, "隔离 1 任务: ${st.active}")
}

@Test
func testExecutorResumeMidway(): Unit {
    // 半途断点：手工构造 checkpoint（2/4 段完成）→ 重跑只合成剩余段
    let cpDir = "/tmp/ppc-cj-ex-resume-cp"
    ensureDirSafe(cpDir)
    removeIfExists("${cpDir}/checkpoint.json")
    let counter = SynthCounter()
    let cfg = ExecutorConfig()
    cfg.segmentMaxLength = 40 // 强制多段
    cfg.maxRetries = 1
    cfg.retryBaseDelayMs = 5.0
    let input = "/tmp/ppc-cj-ex-resume.txt"
    let output = "/tmp/ppc-cj-ex-resume.mp3"
    var sb = StringBuilder()
    for (i in 0..8) {
        sb.append("第${i}段内容，这段文字足够长以触发分段逻辑。")
    }
    writeText(input, sb.toString())
    removeIfExists(output)
    // 预写段文件 0/1（模拟已完成的 2 段）
    let workDir = "${output}.segs"
    ensureDirSafe(workDir)
    let segAudio = silentFramesForMs(MOCK_PARAMS, 500)
    let meta0 = "500.0,0.0"
    let meta1 = "500.0,500.0"
    for ((i, meta) in [(0, meta0), (1, meta1)]) {
        removeIfExists("${workDir}/seg${i}.mp3")
        removeIfExists("${workDir}/seg${i}.mp3.meta")
        let f = File.create("${workDir}/seg${i}.mp3")
        try {
            f.write(segAudio)
        } finally {
            f.close()
        }
        let m = File.create("${workDir}/seg${i}.mp3.meta")
        try {
            m.write(meta.toArray())
        } finally {
            m.close()
        }
    }
    let cpData = CheckpointData(cpDir)
    var task = CheckpointTask(makeTaskId(input, cfg.voice), input, output)
    task.completedSegments = 2
    task.totalSegments = 4
    cpData.upsert(task)
    let ex = TTSExecutor(makeMockSynth(counter), config: cfg, checkpoint: cpData)
    let r = ex.execute(input, output)
    exAssert(r.success, "续传成功: ${r.error ?? ""}")
    exAssert(exists(output), "输出存在")
    // 全部段数 > 2，但只合成了新段（calls 应为总段数-2）
    let totalSegs = r.metrics.segments
    exAssert(totalSegs > 2, "总段数: ${totalSegs}")
    exAssert(counter.calls == totalSegs - 2, "只合成剩余段: ${counter.calls} vs ${totalSegs - 2}")
}

// ============================ 章节切分 ============================

@Test
func testChapterSplitter(): Unit {
    let text = "书名页内容。\n\n第一章 启程\n少年背起行囊。\n山路蜿蜒。\n\n第二章 山谷\n夜色渐深。\n溪水潺潺。\n篝火升起。\n\n第三章 归途\n黎明到来。\n"
    let sp = ChapterSplitter()
    let chapters = sp.split(text)
    // 引言（书名页）+ 3 章
    exAssert(chapters.size == 4, "引言+三章: ${chapters.size}")
    exAssert(chapters[0][0] == "引言", "引言: ${chapters[0][0]}")
    exAssert(chapters[0][1].contains("书名页内容"), "引言内容")
    exAssert(chapters[1][0] == "第一章 启程", "标题 1: ${chapters[1][0]}")
    exAssert(chapters[2][0] == "第二章 山谷", "标题 2")
    exAssert(chapters[3][0] == "第三章 归途", "标题 3")
    exAssert(chapters[1][1].contains("少年背起行囊"), "内容归属 1")
    exAssert(chapters[2][1].contains("溪水潺潺"), "内容归属 2")
    // 无章 → 单章
    let plain = sp.split("没有任何章节标记的普通文本。")
    exAssert(plain.size == 1, "无章单章")
    exAssert(plain[0][0] == "全文", "默认标题")
}

@Test
func testChapterHeadingDetect(): Unit {
    exAssert(isChapterHeading("第一章 开始"), "中文章")
    exAssert(isChapterHeading("第 3 卷 天下"), "卷")
    exAssert(isChapterHeading("Chapter 12"), "英文章")
    exAssert(isChapterHeading("Part II"), "英文部")
    exAssert(isChapterHeading("序章"), "序章")
    exAssert(!isChapterHeading("第二天早上"), "非章节")
    exAssert(!isChapterHeading("普通对话"), "普通行")
    exAssert(!isChapterHeading(""), "空行")
    // 网文数字编号标题（数字直连标题，无分隔符）
    exAssert(isChapterHeading("001好吧我是女娲"), "数字标题")
    exAssert(isChapterHeading("002撞上命运的车轮"), "数字标题2")
    exAssert(isChapterHeading("486终章"), "数字标题3位尾章")
    exAssert(isChapterHeading("043"), "纯编号独立行")
    exAssert(isChapterHeading("328PK"), "编号+ASCII字母标题")
    exAssert(isChapterHeading("079曝光？！"), "标题带语气标点")
    exAssert(isChapterHeading("231土豪，我们做朋友吧"), "标题带逗号")
    exAssert(!isChapterHeading("20岁以前，风小小一直以为自己是个普通人。"), "两位数字正文")
    exAssert(!isChapterHeading("001 标题带空格不在此模式处理"), "带空格数字行不误判")
    exAssert(!isChapterHeading("12345678超过四位的数字编号正文行"), "超4位数字")
    exAssert(!isChapterHeading("20岁生日那天他明白了真相对自己说了一句话呀"), "两位数字开头正文")
    exAssert(!isChapterHeading("2018年秋天他回到了阔别多年的家乡发现一切都已物是人非了"), "四位年份正文超长")
}

// ============================ 批处理 ============================

@Test
func testBatcherExecutor(): Unit {
    let inputDir = "/tmp/ppc-cj-batch-in"
    let outputDir = "/tmp/ppc-cj-batch-out"
    let cpDir = "/tmp/ppc-cj-batch-cp"
    ensureDirSafe(inputDir)
    ensureDirSafe(outputDir)
    ensureDirSafe(cpDir)
    removeIfExists("${cpDir}/checkpoint.json")
    // 两个输入文件
    writeText("${inputDir}/a.txt", "第一个文件的内容。这是一段测试文本。")
    writeText("${inputDir}/b.txt", "第二个文件的内容。这也是测试文本。")
    let counter = SynthCounter()
    let cfg = ExecutorConfig()
    cfg.segmentMaxLength = 200
    cfg.maxRetries = 1
    cfg.retryBaseDelayMs = 5.0
    let ex = TTSExecutor(makeMockSynth(counter), config: cfg, checkpoint: CheckpointData(cpDir))
    let batcher = BatcherExecutor(ex)
    let summary = batcher.executeDir(inputDir, outputDir)
    exAssert(summary.discovered == 2, "发现 2: ${summary.discovered}")
    exAssert(summary.succeeded == 2, "成功 2: ${summary.succeeded}")
    exAssert(exists("${outputDir}/a.mp3"), "a.mp3 存在")
    exAssert(exists("${outputDir}/b.mp3"), "b.mp3 存在")
    // 二轮：断点续传全部跳过
    let callsBefore = counter.calls
    let s2 = batcher.executeDir(inputDir, outputDir)
    exAssert(s2.resumed == 2, "二轮续传 2: ${s2.resumed}")
    exAssert(counter.calls == callsBefore, "二轮零合成")
}

// ============================ 合并器 ============================

@Test
func testAudioMergerFallback(): Unit {
    // 同参数文件 + 标题 → 章节书签路径
    let base = findTestBase()
    let out = "/tmp/ppc-cj-merger-book.mp3"
    removeIfExists(out)
    let merger = AudioMerger()
    let titles = ArrayList<String>()
    titles.add("第一章")
    titles.add("第二章")
    let files = ["${base}/testdata/mp3/s1_1.mp3", "${base}/testdata/mp3/s1_2.mp3"]
    let r = merger.merge(files, out, titles: titles)
    exAssert(r.success, "合并成功")
    exAssert(exists(out), "输出存在")
    exAssert(r.chapterCount == 2, "章节数: ${r.chapterCount}")
    // 无标题 → 常规合并
    let out2 = "/tmp/ppc-cj-merger-plain.mp3"
    removeIfExists(out2)
    let r2 = merger.merge(files, out2)
    exAssert(r2.success, "常规合并成功")
    exAssert(exists(out2), "输出存在")
    // 参数不匹配（书签路径降级 → 常规也失败因参数校验）→ 失败
    let r3 = merger.merge(["${base}/testdata/mp3/s1_1.mp3", "${base}/testdata/mp3/s2_1.mp3"],
        "/tmp/ppc-cj-merger-mix.mp3", titles: titles)
    exAssert(!r3.success, "参数不匹配失败")
}
