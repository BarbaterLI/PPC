package ppc_utils
import std.unittest.*
import std.unittest.testmacro
import std.collection.ArrayList
import std.fs.{File, exists, Directory}
import ppc_yaml.YamlValue

let ENC_DIR = "./testdata/encoding"
let TMP_DIR = "./testdata/tmp-utils"

func setupUtils() {
    if (!exists(TMP_DIR)) {
        Directory.create(TMP_DIR, recursive: true)
    }
}

// ---------------------------------------------------------------------------
// format.cj
// ---------------------------------------------------------------------------

@Test
func testFormatDuration() {
    @Assert(formatDuration(45.34), "45.3s")
    @Assert(formatDuration(59.99), "60.0s") // Python: 59.99<60 → "60.0s"
    @Assert(formatDuration(1425.0), "23m 45s")
    @Assert(formatDuration(3540.0), "59m 0s")
    @Assert(formatDuration(4980.0), "1h 23m")
    @Assert(formatDuration(0.0), "0.0s")
}

@Test
func testFormatBytes() {
    @Assert(formatBytes(0.0), "0 B")
    @Assert(formatBytes(512.0), "512 B")
    @Assert(formatBytes(2048.0), "2.00 KB")
    @Assert(formatBytes(1048576.0), "1.00 MB")
    @Assert(formatBytes(1536.0 * 1048576.0), "1.50 GB")
}

@Test
func testTruncate() {
    @Assert(truncate("short"), "short")
    let pad = "a".repeat(100)
    @Assert(truncate(pad, maxLen: 80), "a".repeat(79) + "…")
    @Assert(truncate("1234567890", maxLen: 5), "1234…")
    @Assert(truncate("abc", maxLen: 1), "abc") // max_len<=1 原样返回
}

// ---------------------------------------------------------------------------
// paths.cj
// ---------------------------------------------------------------------------

@Test
func testSanitizeFilename() {
    @Assert(sanitizeFilename("normal.txt"), "normal.txt")
    @Assert(sanitizeFilename("a<b>c:d\"e|f?g*.txt"), "a_b_c_d_e_f_g_.txt")
    @Assert(sanitizeFilename("  .trailing. . "), "trailing")
    @Assert(sanitizeFilename("..."), "untitled") // 纯点/空格 → 兜底
    @Assert(sanitizeFilename(""), "untitled")
    // 截断后尾部变成 . → 二次剥离（Python 修复行为的黄金用例）
    let long99 = "a".repeat(99)
    @Assert(sanitizeFilename("${long99}.b", maxLength: 100), long99)
    // 截断正常路径
    @Assert(sanitizeFilename("abcdefghij", maxLength: 5), "abcde")
}

extend String {
    func repeat(n: Int64): String {
        var sb = StringBuilder()
        for (_ in 0..n) {
            sb.append(this)
        }
        return sb.toString()
    }
}

@Test
func testPathHelpers() {
    @Assert(normalizePath("a\\\\b//c/"), "a/b/c")
    @Assert(joinPath("/base", "sub/file.txt"), "/base/sub/file.txt")
    @Assert(parentDir("/a/b/c.txt"), "/a/b")
    @Assert(baseName("/a/b/c.txt"), "c.txt")
    @Assert(isLinux() || isWindows() || isMacos(), true)
}

// ---------------------------------------------------------------------------
// files.cj：编码探测与原子写
// ---------------------------------------------------------------------------

@Test
func testStripBom() {
    @Assert(stripBom("\u{FEFF}正文"), "正文")
    @Assert(stripBom("无BOM"), "无BOM")
}

@Test
func testEncodingGolden() {
    // 黄金语料：探测结果与 Python 参照实现完全一致
    let cases = [
        ("sample_utf8.txt", "utf-8"),
        ("sample_gbk.txt", "gb18030"),
        ("sample_utf16le.txt", "utf-16-le"),
        ("sample_utf16be.txt", "utf-16-be"),
        ("sample_utf16bom.txt", "utf-16"),
    ]
    for (c in cases) { let (name, wantEnc) = c
        let path = "${ENC_DIR}/${name}"
        match (quickProbe(path)) {
            case Some(probe) =>
                @Assert(probe.encoding, wantEnc)
            case None =>
                @Assert(false, true) // 文件应可探测
        }
        // 全量解码文本一致性
        let r = readTextAuto(path)
        @Assert(r.text.contains("第"), true)
        @Assert(r.encoding, wantEnc)
    }
}

@Test
func testReadTextAutoStripsBom() {
    let r = readTextAuto("${ENC_DIR}/sample_utf16bom.txt")
    @Assert(r.text.startsWith("第五章"), true) // BOM 已剥离
}

@Test
func testAtomicWriteBytes() {
    setupUtils()
    let target = "${TMP_DIR}/atomic.bin"
    let data = Array<UInt8>(10, repeat: 0xABu8)
    data[0] = 0xFFu8
    data[9] = 0x00u8 // 含 NUL 的任意字节
    let p = atomicWriteBytes(target, data)
    @Assert(p, target)
    let back = File.readFrom(target)
    @Assert(back.size, 10)
    @Assert(back[0], 0xFFu8)
    @Assert(back[9], 0x00u8)
    @Assert(exists("${target}.part"), false) // .part 已被 rename 清除
}

@Test
func testAtomicCopyFile() {
    setupUtils()
    let src = "${TMP_DIR}/src.mp3"
    let dst = "${TMP_DIR}/dst/deep/dst.mp3"
    File.writeTo(src, Array<UInt8>(5, repeat: 0x11u8))
    let p = atomicCopyFile(src, dst)
    @Assert(exists(p), true)
    @Assert(File.readFrom(p).size, 5)
}

// ---------------------------------------------------------------------------
// merge.cj
// ---------------------------------------------------------------------------

func ymap(pairs: Array<(String, YamlValue)>): YamlValue {
    let l = ArrayList<(String, YamlValue)>([])
    for (p in pairs) {
        l.add(p)
    }
    return YMap(l)
}

@Test
func testDeepMerge() {
    // base: {a: 1, n: {x: 1, y: 2}}
    let base = ymap([
        ("a", YInt(1)),
        ("n", ymap([("x", YInt(1)), ("y", YInt(2))])),
    ])
    // override: {b: 9, n: {y: 20, z: 30}}
    let override = ymap([
        ("b", YInt(9)),
        ("n", ymap([("y", YInt(20)), ("z", YInt(30))])),
    ])
    let merged = deepMerge(base, override)
    match (merged) {
        case YMap(pairs) =>
            var aVal: ?YamlValue = None
            var bVal: ?YamlValue = None
            var nVal: ?YamlValue = None
            for (p in pairs) {
                let (k, v) = p
                if (k == "a") { aVal = Some(v) }
                if (k == "b") { bVal = Some(v) }
                if (k == "n") { nVal = Some(v) }
            }
            @Assert(aVal.isSome(), true) // base 键保留
            @Assert(bVal.isSome(), true) // override 新键加入
            match (nVal) {
                case Some(YMap(np)) =>
                    var yVal: ?YamlValue = None
                    var zVal: ?YamlValue = None
                    var xVal: ?YamlValue = None
                    for (p in np) {
                        let (k, v) = p
                        if (k == "x") { xVal = Some(v) }
                        if (k == "y") { yVal = Some(v) }
                        if (k == "z") { zVal = Some(v) }
                    }
                    @Assert(xVal.isSome(), true) // 深层 base 键保留
                    @Assert(yVal.isSome(), true)
                    // y 应为 override 的 20
                    match (yVal) {
                        case Some(YInt(v)) => @Assert(v, 20)
                        case _ => @Assert(false, true)
                    }
                    @Assert(zVal.isSome(), true)
                case _ => @Assert(false, true)
            }
        case _ => @Assert(false, true)
    }
    // 非 map 输入：Python deep_merge(1, "s") 返回 {} → 空映射
    match (deepMerge(YInt(1), YStr("s"))) {
        case YMap(pairs) => @Assert(Int64(pairs.size), 0)
        case _ => @Assert(false, true)
    }
}

@Test
func testFillMissing() {
    // target: {a: 1, sub: {x: 1}}
    let target = ymap([
        ("a", YInt(1)),
        ("sub", ymap([("x", YInt(1))])),
    ])
    // source: {a: 99, b: 2, sub: {x: 98, y: 3}}
    let source = ymap([
        ("a", YInt(99)),
        ("b", YInt(2)),
        ("sub", ymap([("x", YInt(98)), ("y", YInt(3))])),
    ])
    let filled = fillMissing(target, source)
    match (filled) {
        case YMap(pairs) =>
            var aVal: ?YamlValue = None
            var bVal: ?YamlValue = None
            var subVal: ?YamlValue = None
            for (p in pairs) {
                let (k, v) = p
                if (k == "a") { aVal = Some(v) }
                if (k == "b") { bVal = Some(v) }
                if (k == "sub") { subVal = Some(v) }
            }
            // a 保留 target 值（1），不被 source 覆盖
            match (aVal) {
                case Some(YInt(v)) => @Assert(v, 1)
                case _ => @Assert(false, true)
            }
            // b 从 source 补全
            @Assert(bVal.isSome(), true)
            // sub.y 深层补全，sub.x 保留 target 值
            match (subVal) {
                case Some(YMap(np)) =>
                    var xVal: ?YamlValue = None
                    var yVal: ?YamlValue = None
                    for (p in np) {
                        let (k, v) = p
                        if (k == "x") { xVal = Some(v) }
                        if (k == "y") { yVal = Some(v) }
                    }
                    match (xVal) {
                        case Some(YInt(v)) => @Assert(v, 1)
                        case _ => @Assert(false, true)
                    }
                    @Assert(yVal.isSome(), true)
                case _ => @Assert(false, true)
            }
        case _ => @Assert(false, true)
    }
}

// ---------------------------------------------------------------------------
// pools.cj
// ---------------------------------------------------------------------------

@Test
func testObjectPool() {
    let counter = IntCounter()
    let pool = ObjectPool<Int64>({ =>
        counter.bump()
        return counter.value()
    }, maxSize: 2)
    let a = pool.get()
    let b = pool.get()
    @Assert(pool.getStats().created, 2)
    pool.put(a)
    pool.put(b)
    let c = pool.get() // 复用
    @Assert(pool.getStats().reused, 1)
    @Assert(c <= 2, true)
    let stats = pool.getStats()
    @Assert(stats.poolSize, 1) // put 2 个取回 1 个 → 剩 1
}

@Test
func testCircularBuffer() {
    let buf = CircularBuffer<Int64>(maxSize: 3)
    buf.append(1)
    buf.append(2)
    buf.append(3)
    buf.append(4) // 挤掉 1
    @Assert(buf.size(), 3)
    @Assert(buf.isFull(), true)
    let all = buf.getAll()
    @Assert(all.size, 3)
    @Assert(all[0], 2)
    let recent = buf.getRecent(2)
    @Assert(recent.size, 2)
    @Assert(recent[0], 3)
}

@Test
func testPerformanceStats() {
    let stats = PerformanceStats()
    stats.updateSuccess(2.0)
    stats.updateSuccess(4.0)
    stats.updateFailure()
    let s = stats.snapshot()
    @Assert(s.totalTasks, 3)
    @Assert(s.successfulTasks, 2)
    @Assert(s.failedTasks, 1)
    @Assert(s.avgProcessingTime, 3.0)
    @Assert(s.throughputPerHour, 1200.0)
    @Assert(s.successRate > 66.0 && s.successRate < 67.0, true)
}

@Test
func testMemoryMonitorRss() {
    let rss = MemoryMonitor.currentRssBytes()
    @Assert(rss > 0, true) // Linux 下可读
    let mon = MemoryMonitor(thresholdMb: 1) // 极低阈值必触发
    @Assert(mon.checkMemory(), true)
    @Assert(mon.getStats().checkCount >= 1, true)
}

// ---------------------------------------------------------------------------
// syslib.cj
// ---------------------------------------------------------------------------

@Test
func testParseI64() {
    match (parseI64("12345")) {
        case Some(v) => @Assert(v, 12345)
        case None => @Assert(false, true)
    }
    @Assert(parseI64("").isNone(), true)
    @Assert(parseI64("12a").isNone(), true)
    @Assert(parseI64("-5").isNone(), true)
}

@Test
func testSelfPid() {
    @Assert(readSelfPid() > 0, true)
}

class IntCounter {
    var n = 0
    func bump() { n += 1 }
    func value(): Int64 { return n }
}


@Test
func testF3BuiltinGb() {
    // F-3：内置 GB 表解码（不经 iconv 子进程；Windows 亦可用）
    // 黄金向量由 Python codecs 生成
    let nb: Array<UInt8> = [0xC4u8, 0xE3u8, 0xBAu8, 0xC3u8]
    match (convertBytesToUtf8(nb, "gbk")) {
        case Some(s) => @Assert(s, "你好")
        case None => @Assert(false, true)
    }
    let zhong: Array<UInt8> = [0xD6u8, 0xD0u8]
    match (convertBytesToUtf8(zhong, "gb2312")) {
        case Some(s) => @Assert(s, "中")
        case None => @Assert(false, true)
    }
    let eAccent: Array<UInt8> = [0xA8u8, 0xA6u8]
    match (convertBytesToUtf8(eAccent, "gbk")) {
        case Some(s) => @Assert(s, "é")
        case None => @Assert(false, true)
    }
    // gb18030 四字节（U+20000 = 95 32 82 36，Python 实测）
    let supp: Array<UInt8> = [0x95u8, 0x32u8, 0x82u8, 0x36u8]
    match (convertBytesToUtf8(supp, "gb18030")) {
        case Some(s) =>
            let ra = s.toRuneArray()
            @Assert(ra.size, 1)
            @Assert(UInt32(ra[0]), 0x20000u32)
        case None => @Assert(false, true)
    }
    // gbk 拒绝四字节序列（Python 语义）
    match (convertBytesToUtf8(supp, "gbk")) {
        case Some(_) => @Assert(false, true)
        case None => @Assert(true, true)
    }
    // 0x80 在 Python GB 族全部非法 → strict 拒绝
    let euro: Array<UInt8> = [0x80u8]
    match (convertBytesToUtf8(euro, "gbk")) {
        case Some(_) => @Assert(false, true)
        case None => @Assert(true, true)
    }
    // 非法序列（不在尾部）：strict None；tolerant U+FFFD 替换
    // 0xC4 0xE3=你；0x81 0x30=非法两字节；0x61=a
    let bad: Array<UInt8> = [0xC4u8, 0xE3u8, 0x81u8, 0x30u8, 0x61u8]
    match (convertBytesToUtf8(bad, "gbk")) {
        case Some(_) => @Assert(false, true)
        case None => @Assert(true, true)
    }
    match (convertBytesToUtf8(bad, "gbk", tolerant: true)) {
        case Some(s) =>
            let ra = s.toRuneArray()
            // Python: '你\ufffd0a'（0x30 是 ASCII '0'，单独成字）
            @Assert(ra.size, 4)
            @Assert(UInt32(ra[1]), 0xFFFDu32)
            @Assert(ra[2], r'0')
            @Assert(ra[3], r'a')
        case None => @Assert(false, true)
    }
    // 纯 0xFF 0xFE 全非法：strict 拒绝
    let allBad: Array<UInt8> = [0xFFu8, 0xFEu8]
    match (convertBytesToUtf8(allBad, "gbk")) {
        case Some(_) => @Assert(false, true)
        case None => @Assert(true, true)
    }
    // 直接驱动内置路径：混合文本
    let mixed: Array<UInt8> = [0x61u8, 0xC4u8, 0xE3u8, 0x62u8]
    match (gbFamilyDecode(mixed, false, false)) {
        case Some(s) => @Assert(s, "a你b")
        case None => @Assert(false, true)
    }
}

@Test
func testF3FallbackChain() {
    // F-3：firstSomeTraced 通用 fallback 链
    let r = firstSomeTraced<Int64>([
        ("a", { => Option<Int64>.None }),
        ("b", { => Some(42) }),
        ("c", { => Some(99) })
    ])
    match (r) {
        case Some((v, name)) =>
            @Assert(v, 42)
            @Assert(name, "b")
        case None => @Assert(false, true)
    }
    let none = firstSome<Int64>([{ => Option<Int64>.None }, { => Option<Int64>.None }])
    @Assert(none.isNone(), true)
}
