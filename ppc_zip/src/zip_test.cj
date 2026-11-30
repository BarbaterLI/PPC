package ppc_zip

import std.collection.ArrayList
import std.fs.File
import std.unittest.*
import std.unittest.testmacro
import std.env.getVariable
import std.env.getWorkingDirectory
import std.fs.exists

/*
 * P0-4 回归：ZIP 解包对拍（Python zipfile 黄金清单）与路径穿越拒绝。
 */

// 仓库根定位（fallback 链）：PPC_ROOT 环境变量 → cwd 逐级向上找 cjpm.toml+testdata
// （cjpm test 在工作区根执行；移植到任意路径均可运行，对齐计划 F-2）
func ZIPGOLDEN(): String {
    if (let Some(v) <- getVariable("PPC_ROOT")) {
        if (v.size > 0) {
            return "${v}/testdata/zipgolden"
        }
    }
    var dir = getWorkingDirectory().toString()
    var i = 0
    while (i < 8) {
        if (exists("${dir}/cjpm.toml") && exists("${dir}/testdata")) {
            return "${dir}/testdata/zipgolden"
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
    return "${dir}/testdata/zipgolden"
}

@Test
func testUnpackPpcextGolden(): Unit {
    // 黄金清单行：zip|name|size|sha256|method|isDir
    let manifest = String.fromUtf8(File.readFrom("${ZIPGOLDEN()}/manifest.txt"))
    let lines = manifest.split("\n")
    var checked = 0
    for (ln in lines) {
        if (ln.size == 0) {
            continue
        }
        let parts = ln.split("|")
        @Assert(parts.size >= 6, true)
        let zipName = parts[0]
        let entryName = parts[1]
        let wantSize = parseI(parts[2])
        let wantHash = parts[3]
        let wantMethod = parseI(parts[4])
        let wantDir = parts[5] == "True"
        let reader = ZipReader.readFrom("${ZIPGOLDEN()}/${zipName}")
        let entry = reader.findEntry(entryName).getOrThrow()
        @Assert(Int64(entry.method), wantMethod)
        @Assert(entry.isDir, wantDir)
        let data = reader.extract(entry)
        @Assert(data.size, wantSize)
        @Assert(sha256Hex(data), wantHash)
        checked += 1
    }
    // 三个内置 .ppcext 全部条目逐一校验（19 项）
    @Assert(checked, 19)
}

@Test
func testFileListMatchesPython(): Unit {
    // 文件清单与 Python zipfile 完全一致（顺序、名称、数量）
    let balcon = ZipReader.readFrom("${ZIPGOLDEN()}/balcon.ppcext.zip")
    let names = ArrayList<String>()
    for (e in balcon.entries()) {
        names.add(e.name)
    }
    @Assert(names.size, 6)
    @Assert(names[0], "__init__.py")
    @Assert(names[1], "cli.py")
    @Assert(names[2], "extension.py")
    @Assert(names[3], "ffmpeg_tool.py")
    @Assert(names[4], "manifest.yml")
    @Assert(names[5], "runner.py")
    let fanqie = ZipReader.readFrom("${ZIPGOLDEN()}/fanqie.ppcext.zip")
    @Assert(fanqie.entries().size, 8)
}

@Test
func testPathTraversalRejected(): Unit {
    let reader = ZipReader.readFrom("${ZIPGOLDEN()}/evil-traversal.zip")
    var rejected = 0
    var accepted = 0
    for (e in reader.entries()) {
        if (validateEntryName(e.name)) {
            accepted += 1
        } else {
            rejected += 1
        }
    }
    // ../evil-outside.txt、/abs-evil.txt、nested/../../escape.txt 被拒
    @Assert(rejected, 3)
    // normal.txt 通过
    @Assert(accepted, 1)
    // 逐条断言
    @Assert(validateEntryName("../evil-outside.txt"), false)
    @Assert(validateEntryName("/abs-evil.txt"), false)
    @Assert(validateEntryName("nested/../../escape.txt"), false)
    @Assert(validateEntryName("..\\windows-evil.txt"), false)
    @Assert(validateEntryName("C:\\abs.txt"), false)
    @Assert(validateEntryName("normal.txt"), true)
    @Assert(validateEntryName("a/b/c.txt"), true)
    @Assert(validateEntryName("dir/"), true)
}

@Test
func testCrcValidation(): Unit {
    // 中央目录 CRC 被篡改的样本：extract 必须报错（不静默返回错数据）
    let reader = ZipReader.readFrom("${ZIPGOLDEN()}/corrupt-crc.zip")
    match (reader.findEntry("stored.txt")) {
        case Some(e) =>
            var threw = false
            try {
                let d = reader.extract(e)
                let _ = d
            } catch (ex: ZipException) {
                threw = true
            }
            @Assert(threw, true)
        case None => @Assert(false, true)
    }
}

@Test
func testStoredAndDeflateEntries(): Unit {
    // .ppcext 均为 deflate（method 8）；构造 stored 样本验证 method 0
    let reader = ZipReader.readFrom("${ZIPGOLDEN()}/balcon.ppcext.zip")
    for (e in reader.entries()) {
        @Assert(Int64(e.method), 8)
    }
    // 用 Python 生成的 stored zip 对拍
    let stored = ZipReader.readFrom("${ZIPGOLDEN()}/stored-sample.zip")
    match (stored.findEntry("stored.txt")) {
        case Some(e) =>
            @Assert(Int64(e.method), 0)
            let data = stored.extract(e)
            @Assert(String.fromUtf8(data), "stored-content-42\n")
        case None => @Assert(false, true)
    }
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
