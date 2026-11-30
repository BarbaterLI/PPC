package ppc_yaml

import std.collection.ArrayList
import std.fs.File
import std.unittest.*
import std.unittest.testmacro
import std.env.getVariable
import std.env.getWorkingDirectory
import std.fs.exists

/*
 * P0-3 回归：YAML 子集解析与注释往返。
 * 黄金值由 PyYAML safe_load 生成（scripts/gen_yaml_golden.py），
 * 覆盖 PPC 真实 config.yml、cast.yml、.ppcext manifest.yml。
 */

// 仓库根定位（fallback 链）：PPC_ROOT 环境变量 → cwd 逐级向上找 cjpm.toml+testdata
// （cjpm test 在工作区根执行；移植到任意路径均可运行，对齐计划 F-2）
func TESTDATA(): String {
    if (let Some(v) <- getVariable("PPC_ROOT")) {
        if (v.size > 0) {
            return "${v}/testdata"
        }
    }
    var dir = getWorkingDirectory().toString()
    var i = 0
    while (i < 8) {
        if (exists("${dir}/cjpm.toml") && exists("${dir}/testdata")) {
            return "${dir}/testdata"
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
    return "${dir}/testdata"
}

func readFileText(path: String): String {
    return String.fromUtf8(File.readFrom(path))
}

// 扁平转储：与 Python 黄金格式严格一致
func flatten(v: YamlValue, path: String, out: ArrayList<String>): Unit {
    match (v) {
        case YMap(pairs) =>
            if (pairs.size == 0) {
                out.add("${path} = map:[]")
            }
            for ((k, x) in pairs) {
                let p = if (path.size == 0) { k } else { "${path}.${k}" }
                flatten(x, p, out)
            }
        case YSeq(items) =>
            if (items.size == 0) {
                out.add("${path} = seq:[]")
            }
            for (i in 0..items.size) {
                flatten(items[i], "${path}[${i}]", out)
            }
        case YStr(s) => out.add("${path} = str:${s}")
        case YInt(n) => out.add("${path} = int:${n}")
        case YFloat(fv) => out.add("${path} = float:${fmt6(fv)}")
        case YBool(b) => out.add("${path} = bool:${if (b) { "true" } else { "false" }}")
        case YNull => out.add("${path} = null:")
    }
}

// %.6f 等价格式化
func fmt6(fv: Float64): String {
    var v = fv
    var neg = false
    if (v < 0.0) {
        neg = true
        v = -v
    }
    let scaled = v * 1000000.0 + 0.5
    var ip = Int64(scaled / 1000000.0)
    let rem = Int64(scaled) - ip * 1000000
    var frac = rem
    if (frac < 0) {
        frac = 0
    }
    if (frac >= 1000000) {
        ip += 1
        frac -= 1000000
    }
    let fs = padLeft6(frac)
    let head = if (neg && (ip > 0 || frac > 0)) { "-${ip}" } else { "${ip}" }
    return "${head}.${fs}"
}

func padLeft6(v: Int64): String {
    if (v < 10) { return "00000${v}" }
    if (v < 100) { return "0000${v}" }
    if (v < 1000) { return "000${v}" }
    if (v < 10000) { return "00${v}" }
    if (v < 100000) { return "0${v}" }
    return "${v}"
}

func sortLines(lines: Array<String>): Array<String> {
    let arr = lines
    for (i in 1..arr.size) {
        var j = i
        while (j > 0 && arr[j - 1] > arr[j]) {
            let t = arr[j - 1]
            arr[j - 1] = arr[j]
            arr[j] = t
            j -= 1
        }
    }
    return arr
}

// 对拍一个语料文件
func checkGolden(caseName: String): Unit {
    let text = readFileText("${TESTDATA()}/${caseName}.yml")
    let golden = readFileText("${TESTDATA()}/${caseName}.golden.txt")
    let parser = YamlParser(text)
    let root = parser.parse()
    let out = ArrayList<String>()
    flatten(root, "", out)
    let mine = sortLines(out.toArray())
    let gold = golden.split("\n")
    var goldLines = ArrayList<String>()
    for (g in gold) {
        if (g.size > 0) {
            goldLines.add(g)
        }
    }
    @Assert(mine.size, goldLines.size)
    var mismatches = 0
    var shown = 0
    for (i in 0..mine.size) {
        if (mine[i] != goldLines[i]) {
            mismatches += 1
            if (shown < 5) {
                println("MISMATCH[${caseName}] mine='${mine[i]}' gold='${goldLines[i]}'")
                shown += 1
            }
        }
    }
    @Assert(mismatches, 0)
}

@Test
func testParseConfigYml(): Unit {
    checkGolden("config")
}

@Test
func testParseCastYml(): Unit {
    checkGolden("cast")
}

@Test
func testParseManifestYml(): Unit {
    checkGolden("manifest")
}

// ---------------- 注释往返 ----------------

@Test
func testRoundTripConfig(): Unit {
    let text = readFileText("${TESTDATA()}/config.yml")
    let doc = YamlDocument(text)
    // 改值
    @Assert(doc.setValue("tts.concurrency", YInt(20)), true)
    @Assert(doc.setValue("tts.voice", YStr("zh-CN-XiaoxiaoNeural")), true)
    let modified = doc.toText()
    let origLines = text.split("\n")
    let newLines = modified.split("\n")
    @Assert(newLines.size, origLines.size)
    var diffCount = 0
    var commentPartDiff = 0
    for (i in 0..origLines.size) {
        let o = origLines[i]
        let n = newLines[i]
        if (o != n) {
            diffCount += 1
        }
        // 注释段（'#' 起的后缀）必须逐字节保留 —— 含注释的改值行也不例外
        match (o.indexOf("#")) {
            case Some(h) =>
                match (n.indexOf("#")) {
                    case Some(h2) =>
                        if (o[h..o.size] != n[h2..n.size]) {
                            commentPartDiff += 1
                        }
                    case None => commentPartDiff += 1
                }
            case None => ()
        }
    }
    // 仅两行差异
    @Assert(diffCount, 2)
    // 注释保留率 100%
    @Assert(commentPartDiff, 0)
    // 差异行内容校验
    for (i in 0..origLines.size) {
        if (origLines[i] != newLines[i]) {
            let o = origLines[i]
            let n = newLines[i]
            let ok1 = (o == "  concurrency: 15" && n == "  concurrency: 20")
            let ok2 = (o == "  voice: zh-CN-YunxiNeural" && n == "  voice: zh-CN-XiaoxiaoNeural")
            @Assert(ok1 || ok2, true)
        }
    }
    // 改后文本可重新解析且值正确
    let re = YamlParser(modified).parse()
    let tts = mapGet(re, "tts").getOrThrow()
    match (mapGet(tts, "concurrency").getOrThrow()) {
        case YInt(n) => @Assert(n, 20)
        case _ => @Assert(false, true)
    }
}

@Test
func testRoundTripCast(): Unit {
    let text = readFileText("${TESTDATA()}/cast.yml")
    let doc = YamlDocument(text)
    @Assert(doc.setValue("narrator", YStr("zh-CN-YunyangNeural")), true)
    @Assert(doc.setValue("roles.杨砚.rate", YStr("+25%")), true)
    let modified = doc.toText()
    let origLines = text.split("\n")
    let newLines = modified.split("\n")
    @Assert(newLines.size, origLines.size)
    var diffCount = 0
    var commentPartDiff = 0
    for (i in 0..origLines.size) {
        if (origLines[i] != newLines[i]) {
            diffCount += 1
        }
        match (origLines[i].indexOf("#")) {
            case Some(h) =>
                match (newLines[i].indexOf("#")) {
                    case Some(h2) =>
                        if (origLines[i][h..origLines[i].size] != newLines[i][h2..newLines[i].size]) {
                            commentPartDiff += 1
                        }
                    case None => commentPartDiff += 1
                }
            case None => ()
        }
    }
    @Assert(diffCount, 2)
    @Assert(commentPartDiff, 0)
    // 值语义校验
    let re = YamlDocument(modified)
    let root = re.root()
    match (mapGet(root, "narrator").getOrThrow()) {
        case YStr(s) => @Assert(s, "zh-CN-YunyangNeural")
        case _ => @Assert(false, true)
    }
    let roles = mapGet(root, "roles").getOrThrow()
    let yang = mapGet(roles, "杨砚").getOrThrow()
    match (mapGet(yang, "rate").getOrThrow()) {
        case YStr(s) => @Assert(s, "+25%")
        case _ => @Assert(false, true)
    }
}

// ---------------- 显式拒绝 ----------------

func expectReject(text: String, fragment: String): Unit {
    var threw = false
    try {
        YamlParser(text).parse()
    } catch (e: YamlParseException) {
        threw = true
        if (!e.message.contains(fragment)) {
            println("unexpected reject reason: ${e.message}")
            @Assert(false, true)
        }
    }
    @Assert(threw, true)
}

@Test
func testRejectTabIndent(): Unit {
    expectReject("a:\n\tb: 1\n", "制表符")
}

@Test
func testRejectAnchor(): Unit {
    expectReject("a: &anchor 1\nb: *anchor\n", "锚点")
}

@Test
func testRejectMultiDoc(): Unit {
    expectReject("a: 1\n---\nb: 2\n", "多文档流")
}

@Test
func testRejectComplexFlow(): Unit {
    expectReject("a: [1, 2, 3]\n", "流式")
}

@Test
func testRejectBlockScalar(): Unit {
    expectReject("a: |\n  text\n", "块标量")
}

// ---------------- 标量类型 ----------------

@Test
func testScalarTypes(): Unit {
    let p = YamlParser("i: 42\nf: 2.0\nb: true\nn: null\ns: +60%\nq: '~'\ne: \"\"\nu: 12.0.1\n")
    let root = p.parse()
    match (mapGet(root, "i").getOrThrow()) {
        case YInt(v) => @Assert(v, 42)
        case _ => @Assert(false, true)
    }
    match (mapGet(root, "f").getOrThrow()) {
        case YFloat(v) => @Assert(v, 2.0)
        case _ => @Assert(false, true)
    }
    match (mapGet(root, "b").getOrThrow()) {
        case YBool(v) => @Assert(v, true)
        case _ => @Assert(false, true)
    }
    match (mapGet(root, "n").getOrThrow()) {
        case YNull => ()
        case _ => @Assert(false, true)
    }
    match (mapGet(root, "s").getOrThrow()) {
        case YStr(v) => @Assert(v, "+60%")
        case _ => @Assert(false, true)
    }
    // 引号下的 '~' 是字符串
    match (mapGet(root, "q").getOrThrow()) {
        case YStr(v) => @Assert(v, "~")
        case _ => @Assert(false, true)
    }
    match (mapGet(root, "e").getOrThrow()) {
        case YStr(v) => @Assert(v.size, 0)
        case _ => @Assert(false, true)
    }
    // 12.0.1 是字符串
    match (mapGet(root, "u").getOrThrow()) {
        case YStr(v) => @Assert(v, "12.0.1")
        case _ => @Assert(false, true)
    }
}
