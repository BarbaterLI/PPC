package ppc_ansi

/*
 * ppc_ansi 单元测试（M1 / T1.4）。
 *
 * 覆盖：TTY/NO_COLOR 降级、显示宽度（CJK）、进度条、面板纯文本/ANSI 双出口、
 * 表格对齐、布局渲染、错误建议、SimpleProgressHandler 统计流。
 * 所有断言在 noColor=true 下做确定性验证（渲染路径不含环境依赖）。
 */

import std.collection.ArrayList
import std.unittest.*
import std.unittest.testmacro

// 带「条件 + 消息」的轻量断言（@Assert 两参形式是相等比较）
func assertThat(cond: Bool, msg: String): Unit {
    if (!cond) {
        throw IllegalArgumentException("断言失败: ${msg}")
    }
}

// 强制纯文本模式的测试前置
func withNoColor<T>(f: () -> T): T {
    let prev = noColor()
    setNoColor(true)
    try {
        f()
    } finally {
        setNoColor(prev)
    }
}

@Test
func testAnsiDisplayWidth(): Unit {
    assertThat(displayWidth("abc") == 3, "ASCII 宽 1")
    assertThat(displayWidth("中文") == 4, "CJK 宽 2")
    assertThat(displayWidth("a中b") == 4, "混合宽度")
    assertThat(displayWidth("") == 0, "空串")
    assertThat(runeWidth(r'あ') == 2, "假名宽 2")
    assertThat(runeWidth(r'\u{1b}') == 1, "控制字符按 1 处理（简化）")
}

@Test
func testAnsiPadTruncate(): Unit {
    assertThat(padDisplay("中", 4) == "中  ", "右侧填充")
    assertThat(padDisplay("abcd", 3) == "abcd", "超宽不截断")
    let t = truncateDisplay("中文abc更多内容", 7)
    assertThat(displayWidth(t) <= 7, "截断宽度受限: ${t}")
    assertThat(t.endsWith("…"), "截断加省略号")
}

@Test
func testAnsiNoColorDegrades(): Unit {
    withNoColor {
        assertThat(getStyle("error").size == 0, "no_color 时无样式前缀")
        assertThat(paint("hello", "error") == "hello", "no_color 时 paint 原样返回")
    }
}

@Test
func testAnsiStripEscapes(): Unit {
    let s = "\u{1b}[1;38;5;203m红字\u{1b}[0mplain"
    assertThat(stripAnsiEscapes(s) == "红字plain", "剥离 ANSI 后纯文本")
    assertThat(displayWidth(s) > displayWidth(stripAnsiEscapes(s)), "转义序列不计宽")
}

@Test
func testAnsiProgressBar(): Unit {
    assertThat(progressBarText(0, 10) == "[--------------------] 0%", "零进度: ${progressBarText(0, 10)}")
    assertThat(progressBarText(5, 10) == "[##########----------] 50%", "半进度")
    assertThat(progressBarText(10, 10) == "[####################] 100%", "满进度")
    assertThat(progressBarText(7, 0) == "[####################] 100%", "total=0 防除零")
    assertThat(progressBarText(-3, 10) == "[--------------------] 0%", "负进度钳制")
}

@Test
func testAnsiMessage(): Unit {
    let m = Message("success", "转换完成", timestamp: Some("12:00:01"))
    let plain = m.toPlain()
    assertThat(plain.contains("12:00:01"), "时间戳")
    assertThat(plain.contains("转换完成"), "文本")
    assertThat(!plain.contains("\u{1b}"), "纯文本无转义")
    withNoColor {
        assertThat(m.toAnsi() == plain, "no_color 时 ANSI 出口等同纯文本")
    }
}

@Test
func testAnsiPanel(): Unit {
    let lines = ArrayList<String>()
    lines.add("第一行")
    lines.add("第二行")
    let p = Panel(Some("标题"), lines, style: "info")
    let plain = p.toPlain()
    assertThat(plain.startsWith("--- 标题 ---"), "纯文本面板标题")
    assertThat(plain.contains("第一行") && plain.contains("第二行"), "内容行")
    let ansi = p.toAnsi()
    assertThat(ansi.contains("╭") && ansi.contains("╰"), "ANSI 面板边框")
    assertThat(ansi.contains("标题"), "标题保留")
}

@Test
func testAnsiTable(): Unit {
    let headers = ArrayList<String>()
    headers.add("命令")
    headers.add("说明")
    let t = Table(Some("常用命令"), headers)
    let row1 = ArrayList<String>()
    row1.add("convert")
    row1.add("转换文档")
    t.addRow(row1)
    let row2 = ArrayList<String>()
    row2.add("batch")
    row2.add("批量处理")
    t.addRow(row2)
    let plain = t.toPlain()
    assertThat(plain.contains("--- 常用命令 ---"), "表格标题")
    assertThat(plain.contains("convert"), "单元格")
    // CJK 对齐：两行的"说明"列起点一致
    let lines = plain.split("\n").toArray()
    assertThat(lines.size >= 4, "标题+表头+分隔+2行")
    let idx1 = lines[2].indexOf("转换")
    let idx2 = lines[3].indexOf("批量")
    assertThat(idx1 == idx2, "中文列对齐: ${idx1} vs ${idx2}")
}

@Test
func testAnsiKeyValue(): Unit {
    let kv = KeyValueList()
    kv.add("总任务", "10")
    kv.add("失败", "0")
    let plain = kv.toPlain()
    assertThat(plain.contains("总任务: 10"), "键值行")
    assertThat(plain.contains("失败: 0"), "第二行")
}

@Test
func testAnsiWelcomeLayout(): Unit {
    let cmds = ArrayList<(String, String)>()
    cmds.add(("convert", "转换文档为有声书"))
    let tips = ArrayList<String>()
    tips.add("ppc convert book.txt")
    let w = WelcomeLayout("12.0.1", "批量文本转语音", cmds, tips)
    let plain = w.toPlain()
    assertThat(plain.contains("PPC_NEXT"), "品牌")
    assertThat(plain.contains("版本 12.0.1"), "版本号")
    assertThat(plain.contains("convert"), "命令表")
    assertThat(plain.contains("快速入门"), "提示卡")
}

@Test
func testAnsiDashboardLayout(): Unit {
    let d = TaskDashboardLayout(10, 6, 1, Some("第三章"), 1.5, 40.0, 2.0)
    let plain = d.toPlain()
    assertThat(plain.contains("实时任务看板 - 第三章"), "当前任务")
    assertThat(plain.contains("7/10"), "进度计数")
    assertThat(plain.contains("40s"), "已用时间")
    assertThat(plain.contains("2s"), "预计剩余")
}

@Test
func testAnsiCompletionLayout(): Unit {
    let errs = ArrayList<(String, Int64)>()
    errs.add(("NetworkError", 3))
    errs.add(("TimeoutError", 1))
    let c = CompletionReportLayout(10, 9, 1, 120.0, errs, 2)
    assertThat(c.successRate() == 90.0, "成功率")
    let plain = c.toPlain()
    assertThat(plain.contains("优秀"), "≥90% 优秀")
    assertThat(plain.contains("NetworkError"), "错误分布")
    assertThat(plain.contains("75.0%"), "错误占比")
    let low = CompletionReportLayout(10, 5, 5, 10.0, errs, 0)
    assertThat(low.toPlain().contains("需改进"), "<70% 需改进")
}

@Test
func testAnsiErrorLayout(): Unit {
    let sugg = ArrayList<String>()
    sugg.add("检查网络")
    let e = ErrorLayout("NetworkError", "连接超时", sugg)
    let plain = e.toPlain()
    assertThat(plain.contains("出错了"), "标题")
    assertThat(plain.contains("连接超时"), "消息")
    assertThat(plain.contains("检查网络"), "建议")
}

@Test
func testAnsiStepLayout(): Unit {
    let steps = ArrayList<(String, StepStatus)>()
    steps.add(("解析配置", StepStatus.Done))
    steps.add(("合成音频", StepStatus.Running))
    steps.add(("写输出", StepStatus.Pending))
    let plain = StepLayout(steps).toPlain()
    assertThat(plain.contains("第1步：解析配置"), "步骤 1")
    assertThat(plain.contains("第3步：写输出"), "步骤 3")
}

@Test
func testAnsiErrorSuggestions(): Unit {
    let s1 = ErrorSuggestions.getSuggestions("FileNotFoundError")
    assertThat(s1.size == 3, "内置建议数")
    assertThat(s1.contains("检查文件路径是否正确"), "建议内容")
    let s2 = ErrorSuggestions.getSuggestions("NoSuchType")
    assertThat(s2.contains("查看详细日志获取更多信息"), "未知类型回落 default")
    let custom = ArrayList<String>()
    custom.add("自定义建议")
    ErrorSuggestions.addSuggestion("MyError", custom)
    assertThat(ErrorSuggestions.getSuggestions("MyError").contains("自定义建议"), "可扩展")
}

@Test
func testAnsiBusinessPanels(): Unit {
    let ep = errorPanel("合成失败", errorType: "TtsError")
    assertThat(ep.toPlain().contains("合成失败"), "错误面板消息")
    let sp = successPanel("全部完成")
    assertThat(sp.toPlain().contains("全部完成"), "成功面板")
    assertThat(sp.toPlain().contains("成功"), "成功标题")
    let wp = warningPanel("磁盘空间不足", hint: Some("请清理临时目录"))
    assertThat(wp.toPlain().contains("请清理临时目录"), "警告提示")
    let stats = ArrayList<(String, String)>()
    stats.add(("段数", "12"))
    let stp = statsPanel(stats)
    assertThat(stp.toPlain().contains("段数  12"), "统计面板")
    let rp = completionReportPanel(10, 10, 0, 60.0)
    assertThat(rp.toPlain().contains("100.0%"), "完成报告成功率")
    assertThat(miniProgressBar(5, 10) == "[##########----------] 50%", "迷你进度条")
}

@Test
func testAnsiHandlerStats(): Unit {
    withNoColor {
        let h = SimpleProgressHandler(4, render: false)
        h.start()
        h.registerTask("t1", "第一章")
        h.registerTask("t2", "第二章")
        h.onTaskStart("t1")
        h.onTaskComplete("t1", true)
        h.onTaskStart("t2")
        h.onRetry("t2", 1, "网络超时", 1.0)
        h.onTaskComplete("t2", false, error: Some("重试耗尽"))
        h.onSegmentComplete(true)
        h.stop()
        let (total, done, fail, _, rate, _) = h.getStats()
        assertThat(done == 2, "完成数 2: ${done}")
        assertThat(fail == 1, "失败数 1: ${fail}")
        assertThat(total == 4, "总数 4: ${total}")
        assertThat(rate == 50.0, "成功率 50%: ${rate}")
        assertThat(h.totalRetriesCount() == 1, "重试计数")
    }
}

@Test
func testAnsiIcons(): Unit {
    setNoEmoji(true)
    assertThat(getIcon("success") == "+", "no_emoji 用 ASCII")
    setNoEmoji(false)
    assertThat(getIcon("success") == "✓", "emoji 形态")
    setNoEmoji(true)
    assertThat(getIcon("unknown-icon") == "", "未知图标空串")
}
