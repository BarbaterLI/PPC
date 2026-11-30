package ppc_text

import std.collection.ArrayList
import std.collection.HashMap
import std.unittest.*
import stdx.encoding.json.JsonValue
import std.unittest.testmacro

/*
 * ppc_text 单元测试（M3 / T3.1-T3.4）。
 */

@Test
func testShortTextSingleSegment(): Unit {
    let seg = TextSegmenter()
    let out = seg.split("你好，世界。", 100)
    assertThat(out.size == 1, "应为 1 段")
}

@Test
func testLengthStrategy(): Unit {
    let seg = TextSegmenter(strategy: SplitStrategy.Length)
    let text = "这是一段很长的中文文本需要被切分".repeatStr(20)
    let out = seg.split(text, 50)
    assertThat(out.size > 1, "应切成多段")
    for (s in out) {
        assertThat(s.toRuneArray().size <= 50, "每段不超上限")
    }
}

@Test
func testPunctuationBoundary(): Unit {
    let seg = TextSegmenter()
    var sb = StringBuilder()
    for (i in 0..80) {
        sb.append("第${i}句话的内容。")
    }
    let out = seg.split(sb.toString(), 60)
    for (s in out) {
        assertThat(s.toRuneArray().size <= 60, "段长受限")
    }
    assertThat(out.size >= 2, "应切多段")
}

@Test
func testSanitizeControlChars(): Unit {
    let seg = TextSegmenter()
    let cleaned = seg.sanitize("正常\u{0002}文本\u{200B}内容")
    assertThat(!cleaned.contains("\u{0002}"), "控制字符被移除")
    assertThat(!cleaned.contains("\u{200B}"), "零宽字符被移除")
    assertThat(cleaned == "正常文本内容", "净化结果: ${cleaned}")
}

@Test
func testMergeShortSegments(): Unit {
    let segs = ArrayList<String>()
    segs.add("长片段" + "字".repeatStr(50))
    segs.add("短")
    let out = mergeShortSegments(segs, 100, 10)
    assertThat(out.size == 1, "短片段应被合并")
}

@Test
func testChapterAware(): Unit {
    let seg = TextSegmenter(strategy: SplitStrategy.ChapterAware)
    // 对齐 Python：总长 ≤ max_length 时整段返回（策略不执行）；
    // 用超长文本验证章节边界优先切分。
    var sb = StringBuilder()
    sb.append("第一章 开始\n")
    for (i in 0..120) {
        sb.append("第一章的内容在夜晚的山谷里展开着故事。\n")
    }
    sb.append("第二章 继续\n")
    for (i in 0..120) {
        sb.append("第二章的情节继续深入人物关系逐渐清晰。\n")
    }
    let text = sb.toString()
    assertThat(text.toRuneArray().size > 1000, "预置超长文本")
    let short = TextSegmenter(strategy: SplitStrategy.ChapterAware)
    let shortOut = short.split("第一章 开始\n内容\n第二章 继续\n更多", 1000)
    assertThat(shortOut.size == 1, "短文本整段返回: ${shortOut.size}")
    let out = seg.split(text, 1000)
    assertThat(out.size >= 2, "超长文本应按章切分，实际 ${out.size}")
    assertThat(out[0].startsWith("第一章"), "保留章节标题")
}

@Test
func testLinebreaks(): Unit {
    let out = TextNormalizer.normalizeLinebreaks("a\r\nb\rc\nd")
    assertThat(out == "a\nb\nc\nd", "换行统一: ${out}")
}

@Test
func testFullWidthPunctuation(): Unit {
    let out = TextNormalizer.normalizePunctuations("你好，世界。")
    assertThat(out == "你好,世界.", "全角转半角: ${out}")
}

@Test
func testIntToCn(): Unit {
    assertThat(intToCn("0") == "零", "0")
    assertThat(intToCn("5") == "五", "5")
    assertThat(intToCn("10") == "十", "10")
    assertThat(intToCn("15") == "十五", "15")
    assertThat(intToCn("100") == "一百", "100")
    assertThat(intToCn("105") == "一百零五", "105")
    assertThat(intToCn("1234") == "一千二百三十四", "1234")
    assertThat(intToCn("10000") == "一万", "10000")
    assertThat(intToCn("-7") == "负七", "-7")
}

@Test
func testDecimalToCn(): Unit {
    assertThat(decimalToCn("5.5") == "五点五", "5.5")
    assertThat(decimalToCn("10.25") == "十点二五", "10.25")
}

@Test
func testNormalizeNumberRule(): Unit {
    let n = TextNormalizer()
    let out = n.normalize("共3个人")
    assertThat(out == "共三个人", "数字转写: ${out}")
}

@Test
func testDateRulePriority(): Unit {
    let n = TextNormalizer()
    let out = n.normalize("2024-01-05")
    assertThat(out == "二千零二十四年一月五日", "日期优先于数字: ${out}")
}

@Test
func testUnitRule(): Unit {
    let n = TextNormalizer()
    let out = n.normalize("重5kg")
    assertThat(out == "重五kg", "单位: ${out}")
}

@Test
func testUrlEmail(): Unit {
    let n = TextNormalizer()
    let out = n.normalize("访问 https://example.com/x 发邮件给 a@b.com")
    assertThat(out.contains("链接"), "URL 替换")
    assertThat(out.contains("邮箱地址"), "邮箱替换")
}

@Test
func testEnglishAbbrev(): Unit {
    let n = TextNormalizer()
    let out = n.normalize("Mr. Smith 说")
    assertThat(out.contains("Mister"), "缩写展开: ${out}")
}

@Test
func testRollback(): Unit {
    let n = TextNormalizer()
    let result = n.apply("共 3 个，测试。")
    let back = result.rollback()
    assertThat(back == "共 3 个，测试。", "完全还原: ${back}")
}

@Test
func testEmptyLineCollapse(): Unit {
    let n = TextNormalizer()
    // 对齐 Python：max_consecutive_empty_lines=2 → 保留 2 个空行（3 个 \n）
    let out = n.normalize("a\n\n\n\n\nb")
    assertThat(out == "a\n\n\nb", "空行压缩: ${out}")
}

@Test
func testNoRolesAllNarration(): Unit {
    let roles = ArrayList<String>()
    let turns = splitSpeakerTurns("李明说：“你好。”", roles)
    assertThat(turns.size == 1, "无角色 → 单轮")
    assertThat(turns[0].speaker.isNone(), "旁白")
}

@Test
func testLabelBefore(): Unit {
    let roles = ArrayList<String>()
    roles.add("李明")
    let m = RoleMatcher(roles)
    let a1 = m.labelBefore("，李明：", false)
    assertThat(a1.isSome(), "A1 前向标签")
    assertThat(a1.getOrThrow() == "李明", "角色名")
    let a2 = m.labelBefore("，李明说，", true)
    assertThat(a2.isSome(), "A2 动词+逗号")
    let a3 = m.labelBefore("王芳问：李明笑道：", false)
    assertThat(a3.isSome(), "A1 复合")
    assertThat(a3.getOrThrow() == "李明", "最左匹配")
}

@Test
func testVerbAfter(): Unit {
    let roles = ArrayList<String>()
    roles.add("王芳")
    let m = RoleMatcher(roles)
    let v = m.verbAfter("，王芳笑着说")
    assertThat(v.isSome(), "后向动词")
    assertThat(v.getOrThrow() == "王芳", "角色")
    let no = m.verbAfter("，天气很好")
    assertThat(no.isNone(), "无归因")
}

@Test
func testQuoteAttribution(): Unit {
    let roles = ArrayList<String>()
    roles.add("李明")
    roles.add("王芳")
    let text = "李明说：“你好啊。”\n王芳笑道：“你也好。”"
    let turns = splitSpeakerTurns(text, roles)
    var liCount = 0
    var wangCount = 0
    for (t in turns) {
        match (t.speaker) {
            case Some(s) =>
                if (s == "李明") {
                    liCount += 1
                }
                if (s == "王芳") {
                    wangCount += 1
                }
            case None => ()
        }
    }
    assertThat(liCount >= 1, "李明有对白")
    assertThat(wangCount >= 1, "王芳有对白")
}

@Test
func testColonDirectSpeech(): Unit {
    let roles = ArrayList<String>()
    roles.add("李明")
    let turns = splitSpeakerTurns("李明：今天天气不错。\n继续内容。", roles)
    var found = false
    for (t in turns) {
        match (t.speaker) {
            case Some(s) =>
                if (s == "李明" && t.text.contains("今天")) {
                    found = true
                }
            case None => ()
        }
    }
    assertThat(found, "冒号直述归给角色")
}

@Test
func testUnclosedQuoteIsNarration(): Unit {
    let roles = ArrayList<String>()
    roles.add("李明")
    let turns = splitSpeakerTurns("“不闭合的引号内容继续", roles)
    assertThat(turns.size >= 1, "不抛异常")
}

@Test
func testCoalesce(): Unit {
    let roles = ArrayList<String>()
    roles.add("李明")
    let turns = splitSpeakerTurns("李明说：“你好。”李明又说：“再见。”", roles)
    // 对齐 Python：4 轮（旁白/对白交替；不相邻的同说话人不合并）
    assertThat(turns.size == 4, "轮次数对齐 Python: ${turns.size}")
}

@Test
func testProsodyNormalize(): Unit {
    assertThat(normalizeRate("+15%") == "+15%", "正rate")
    assertThat(normalizeRate("15%") == "+15%", "缺省符号")
    assertThat(normalizePitch("-10Hz") == "-10Hz", "负pitch")
    try {
        normalizeRate("abc")
        assertThat(false, "应报错")
    } catch (_: Exception) {
        assertThat(true, "非法输入报错")
    }
}

@Test
func testProsodyCompose(): Unit {
    assertThat(composeRate("+10%", offset: "+20%") == "+30%", "合成")
    assertThat(composeRate("+90%", offset: "+50%") == "+100%", "夹取上限")
    assertThat(composePitch("-50Hz", offset: "-80Hz") == "-100Hz", "pitch 夹取")
}

@Test
func testCastFromParts(): Unit {
    let roles = HashMap<String, String>()
    roles.add("李明", "zh-CN-YunyangNeural")
    let cast = Cast.fromPartsDirect(roles, Some("zh-CN-YunxiNeural"), None)
    let (voice, _) = cast.profileFor(Some("李明"), "fallback")
    assertThat(voice == "zh-CN-YunyangNeural", "角色音色")
    let (nv, _) = cast.profileFor(None, "fallback")
    assertThat(nv == "zh-CN-YunxiNeural", "旁白音色")
    // 对齐 Python：未登记角色回落链 default → narrator → fallback
    let (dv, _) = cast.profileFor(Some("未知"), "fallback")
    assertThat(dv == "zh-CN-YunxiNeural", "未登记回落到 narrator: ${dv}")
}

@Test
func testDetectSpeaker(): Unit {
    let roles = HashMap<String, String>()
    roles.add("李明", "v1")
    roles.add("王芳", "v2")
    let cast = Cast.fromPartsDirect(roles, None, None)
    match (cast.detectSpeaker("李明说：“你好”")) {
        case Some(s) => assertThat(s == "李明", "检测到李明")
        case None => assertThat(false, "应检测到")
    }
}

@Test
func testEstimateTokens(): Unit {
    let t = estimateTokens("")
    assertThat(t == 0, "空文本")
    let cjk = estimateTokens("五个中文字")
    assertThat(cjk == 13, "中文按 1:1 + 开销: ${cjk}")
}

@Test
func testConnectionCount(): Unit {
    assertThat(connectionCount(0) == 0, "0")
    assertThat(connectionCount(1) == 1, "1 字节")
    assertThat(connectionCount(4096) == 1, "恰一连接")
    assertThat(connectionCount(4097) == 2, "超一连接")
    assertThat(connectionCount(8192) == 2, "两连接")
}

@Test
func testPlanMergeAdjacent(): Unit {
    let segs = ArrayList<String>()
    let voices = ArrayList<String>()
    segs.add("第一段短文本")
    voices.add("v1")
    segs.add("第二段短文本")
    voices.add("v1")
    segs.add("第三段另一音色")
    voices.add("v2")
    let plan = planMerge(segs, voices, onlyShort: false, scope: MergeScope.Adjacent)
    assertThat(plan.segmentCount == 3, "段数")
    assertThat(plan.requestCount() <= 3, "请求数不超段数")
}

@Test
func testPlanMergePool(): Unit {
    let segs = ArrayList<String>()
    let voices = ArrayList<String>()
    segs.add("李明的台词一")
    voices.add("v1")
    segs.add("旁白内容")
    voices.add("v2")
    segs.add("李明的台词二")
    voices.add("v1")
    let plan = planMerge(segs, voices, onlyShort: false, scope: MergeScope.Pool)
    var mergedV1 = false
    for (r in plan.requests) {
        if (r.voice == "v1" && r.isMerged()) {
            mergedV1 = true
        }
    }
    assertThat(mergedV1, "池化合并不相邻同音色")
    var indices = ArrayList<Int64>()
    for (r in plan.requests) {
        for (i in r.pieceIndices) {
            indices.add(i)
        }
    }
    assertThat(indices.size == 3, "全部片段入计划")
}

@Test
func testFingerprintStable(): Unit {
    let a = textFingerprint("同样的文本")
    let b = textFingerprint("同样的文本")
    let c = textFingerprint("不同的文本")
    assertThat(a == b, "同文本同指纹")
    assertThat(a != c, "异文本异指纹")
}

@Test
func testMarkers(): Unit {
    // 对齐 Python：speakers 数量 = 引号区间数；标记插在引号前
    let speakers = ArrayList<Option<String>>()
    speakers.add(Some("李明"))
    let marked = renderMarkers("“你好。”他说。", speakers)
    assertThat(marked.contains("[voice:李明]“你好。”"), "渲染标记: ${marked}")
    let stripped = stripMarkers(marked)
    assertThat(stripped == "“你好。”他说。", "剥离标记还原: ${stripped}")
    assertThat(!stripped.contains("[voice:"), "无残留标记")
    // 数量不匹配 → 抛异常（对齐 Python）
    let bad = ArrayList<Option<String>>()
    bad.add(Some("李明"))
    bad.add(None)
    var threw = false
    try {
        let _ = renderMarkers("“你好。”", bad)
    } catch (_: Exception) {
        threw = true
    }
    assertThat(threw, "数量不匹配应报错")
}

@Test
func testQuoteSpans(): Unit {
    let spans = quoteSpans("“第一句”“第二句”")
    assertThat(spans.size == 2, "两个引号区间")
}

@Test
func testSplitChunks(): Unit {
    var sb = StringBuilder()
    for (i in 0..50) {
        sb.append("段落${i}的内容。\n")
    }
    let chunks = splitChunks(sb.toString(), 200)
    assertThat(chunks.size > 1, "应分多块")
    for (c in chunks) {
        assertThat(c.toRuneArray().size <= 200, "块大小受限")
    }
}

@Test
func testDiscoverCandidates(): Unit {
    let chapters = ArrayList<String>()
    chapters.add("李明说道：“你好。”然后李明摇头。")
    chapters.add("王芳笑道：“再见。”")
    let cands = discoverCandidates(chapters)
    var hasLi = false
    for (c in cands) {
        if (c.name == "李明") {
            hasLi = true
        }
    }
    assertThat(hasLi, "应召回李明，实际: ${cands.size} 个候选")
}

@Test
func testExtractJsonObject(): Unit {
    match (extractJsonObject("前缀说明 {\"a\": 1} 后缀")) {
        case Some(o) => assertThat(o.has("a"), "提取到对象")
        case None => assertThat(false, "应提取到")
    }
    match (extractJsonObject("```json\n{\"runs\": [[0,1,\"李明\"]]}\n```")) {
        case Some(o) => assertThat(o.has("runs"), "代码块提取")
        case None => assertThat(false, "应提取到")
    }
    assertThat(extractJsonObject("没有 JSON").isNone(), "无 JSON 返回 None")
}

@Test
func testExpandRuns(): Unit {
    let raw = JsonValue.fromStr("[[0,2,\"李明\"],[3,3,\"?\"]]")
    let arr = ArrayList<JsonValue>()
    let rawArr = raw.asArray()
    for (i in 0..rawArr.size()) {
        match (rawArr.get(i)) {
            case Some(v) => arr.add(v)
            case None => ()
        }
    }
    let (speakers, problem) = expandRuns(arr, 4)
    match (speakers) {
        case Some(list) =>
            assertThat(list.size == 4, "长度 4")
            assertThat(list[0] == "李明", "游程展开")
            assertThat(list[3] == "?", "末项")
        case None => assertThat(false, "展开失败: ${problem}")
    }
    // 重叠 → 拒绝
    let bad = JsonValue.fromStr("[[0,2,\"a\"],[2,3,\"b\"]]")
    let badArr = ArrayList<JsonValue>()
    let badRaw = bad.asArray()
    for (i in 0..badRaw.size()) {
        match (badRaw.get(i)) {
            case Some(v) => badArr.add(v)
            case None => ()
        }
    }
    let (none_, _) = expandRuns(badArr, 4)
    assertThat(none_.isNone(), "重叠拒绝")
    // 覆盖不全 → 拒绝
    let gap = JsonValue.fromStr("[[0,1,\"a\"]]")
    let gapArr = ArrayList<JsonValue>()
    let gapRaw = gap.asArray()
    for (i in 0..gapRaw.size()) {
        match (gapRaw.get(i)) {
            case Some(v) => gapArr.add(v)
            case None => ()
        }
    }
    let (none2, _) = expandRuns(gapArr, 4)
    assertThat(none2.isNone(), "覆盖不全拒绝")
}

extend String {
    func repeatStr(n: Int64): String {
        var sb = StringBuilder()
        for (_ in 0..n) {
            sb.append(this)
        }
        sb.toString()
    }
}

// 带「条件 + 消息」的轻量断言（@Assert 两参形式是相等比较）
func assertThat(cond: Bool, msg: String): Unit {
    if (!cond) {
        throw IllegalArgumentException("断言失败: ${msg}")
    }
}
