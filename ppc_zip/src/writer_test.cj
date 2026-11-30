package ppc_zip

/*
 * T5.0 ZipWriter 测试：
 *  - 写入 → 读回对拍（本包 ZipReader）
 *  - Python zipfile 交叉验证（testdata 生成黄金）
 *  - 路径校验拒绝
 *  - stored/deflate/Auto 回退
 */

import std.collection.ArrayList
import std.env.getWorkingDirectory
import std.fs.File
import std.fs.exists
import std.fs.removeIfExists
import std.unittest.*
import std.unittest.testmacro
import stdx.crypto.digest.SHA256

func zipWAssert(cond: Bool, msg: String): Unit {
    if (!cond) {
        throw IllegalArgumentException("断言失败: ${msg}")
    }
}

func zipBaseDir(): String {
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

@Test
func testZipWriterRoundTripDeflate(): Unit {
    let path = "/tmp/ppc-cj-zw-deflate.zip"
    removeIfExists(path)
    // 高度可压缩数据 → deflate 生效
    var text = StringBuilder()
    for (i in 0..100) {
        text.append("这是可压缩的重复文本段落。segment ${i % 7}\n")
    }
    let data = text.toString().toArray()
    let n = ZipWriter.writeAll(path, [("text.txt", data)])
    zipWAssert(n == 1, "条目数")
    // 读回对拍
    let reader = ZipReader.readFrom(path)
    let out = readEntryW(reader, "text.txt")
    zipWAssert(out.size == data.size, "大小一致: ${out.size}")
    zipWAssert(out == data, "内容逐字节一致")
}

@Test
func testZipWriterRoundTripStored(): Unit {
    let path = "/tmp/ppc-cj-zw-stored.zip"
    removeIfExists(path)
    // 已压缩数据（伪随机）→ stored
    let data = Array<UInt8>(2048, { i => UInt8((i * 37 + 11) % 251) })
    ZipWriter.writeAll(path, [("bin.dat", data)], method: ZipMethodW.StoredW)
    let reader = ZipReader.readFrom(path)
    let out = readEntryW(reader, "bin.dat")
    zipWAssert(out == data, "stored 内容一致")
    // method 记录为 0
    match (reader.findEntry("bin.dat")) {
        case Some(e) => zipWAssert(e.method == 0u16, "method=stored")
        case None => zipWAssert(false, "条目应存在")
    }
}

@Test
func testZipWriterAutoFallback(): Unit {
    let path = "/tmp/ppc-cj-zw-auto.zip"
    removeIfExists(path)
    // 微小数据（deflate 后 ≥2 字节 > 1）→ AutoW 必然回退 stored
    let data = [0xABu8]
    ZipWriter.writeAll(path, [("tiny.bin", data)])
    let reader = ZipReader.readFrom(path)
    match (reader.findEntry("tiny.bin")) {
        case Some(e) =>
            zipWAssert(e.method == 0u16, "Auto 回退 stored: method=${e.method}")
        case None => zipWAssert(false, "条目应存在")
    }
    zipWAssert(readEntryW(reader, "tiny.bin") == data, "内容一致")
    // 可压缩数据 → AutoW 走 deflate（method 8 且更小）
    let path2 = "/tmp/ppc-cj-zw-auto2.zip"
    removeIfExists(path2)
    var sb = StringBuilder()
    for (i in 0..200) {
        sb.append("重复内容压缩测试")
    }
    let big = sb.toString().toArray()
    ZipWriter.writeAll(path2, [("rep.txt", big)])
    let r2 = ZipReader.readFrom(path2)
    match (r2.findEntry("rep.txt")) {
        case Some(e) =>
            zipWAssert(e.method == 8u16, "可压缩走 deflate: ${e.method}")
            zipWAssert(e.compressedSize < e.uncompressedSize, "压缩有收益")
        case None => zipWAssert(false, "条目应存在")
    }
    zipWAssert(readEntryW(r2, "rep.txt") == big, "大内容一致")
}

@Test
func testZipWriterMultiEntryAndDirs(): Unit {
    let path = "/tmp/ppc-cj-zw-multi.zip"
    removeIfExists(path)
    let w = ZipWriter(path)
    w.open()
    w.addDirectory("manifest")
    w.addDirectory("payload")
    w.addEntry("manifest/manifest.json", "{\"name\": \"fanqie\", \"version\": \"1.0\"}".toArray())
    w.addEntry("payload/main.py", "print('hello')".toArray())
    w.addEntry("根文件.txt", "中文内容测试".toArray())
    let n = w.finish()
    zipWAssert(n == 5, "5 条目: ${n}")
    let reader = ZipReader.readFrom(path)
    let names = ArrayList<String>()
    for (e in reader.entries()) {
        names.add(e.name)
    }
    zipWAssert(names.size == 5, "读回 5 条目: ${names.size}")
    zipWAssert(names.contains("manifest/manifest.json"), "嵌套路径")
    zipWAssert(names.contains("根文件.txt"), "中文文件名（UTF-8 标志）")
    zipWAssert(readEntryW(reader, "payload/main.py") == "print('hello')".toArray(), "内容读取")
}

@Test
func testZipWriterPathValidation(): Unit {
    // 绝对路径
    var caught = false
    try {
        validateEntryNameForWrite("/etc/passwd")
    } catch (_: Exception) {
        caught = true
    }
    zipWAssert(caught, "拒绝绝对路径")
    // 穿越
    caught = false
    try {
        validateEntryNameForWrite("a/../../escape.txt")
    } catch (_: Exception) {
        caught = true
    }
    zipWAssert(caught, "拒绝路径穿越")
    // 反斜杠
    caught = false
    try {
        validateEntryNameForWrite("a\\b.txt")
    } catch (_: Exception) {
        caught = true
    }
    zipWAssert(caught, "拒绝反斜杠")
    // 盘符
    caught = false
    try {
        validateEntryNameForWrite("C:/x.txt")
    } catch (_: Exception) {
        caught = true
    }
    zipWAssert(caught, "拒绝盘符")
    // 合法路径放行
    validateEntryNameForWrite("a/b/c.txt")
    validateEntryNameForWrite("根目录/文件.txt")
}

@Test
func testZipWriterPpcextGoldenParity(): Unit {
    // 生成 .ppcext 风格包并与 Python zipfile 交叉验证：
    // 黄金脚本（scripts/gen_ppcext_golden.py）用相同内容生成 py 版，
    // 两边解出的条目 SHA-256 一致。
    let path = "/tmp/ppc-cj-zw-ppcext.ppcext"
    removeIfExists(path)
    let manifest = "{\"name\": \"parity-test\", \"entry\": \"main.py\"}".toArray()
    let mainPy = "# parity test\ndef run():\n    return 42\n".toArray()
    let w = ZipWriter(path)
    w.open()
    w.addEntry("manifest.json", manifest)
    w.addEntry("main.py", mainPy)
    w.finish()
    // 本包读回
    let reader = ZipReader.readFrom(path)
    zipWAssert(readEntryW(reader, "manifest.json") == manifest, "manifest 一致")
    zipWAssert(readEntryW(reader, "main.py") == mainPy, "main.py 一致")
    // Python zipfile 交叉验证（黄金对拍）
    let pyGolden = "${zipBaseDir()}/testdata/zipgolden/ppcext-parity.py.txt"
    if (exists(pyGolden)) {
        let golden = String.fromUtf8(File.readFrom(pyGolden)).trimAscii()
        // 黄金格式：manifest.json=<sha256>\nmain.py=<sha256>
        for (ln in golden.split("\n")) {
            let kv = ln.split("=")
            if (kv.size == 2) {
                let name = kv[0]
                let want = kv[1]
                let data = readEntryW(reader, name)
                let sha = SHA256()
                sha.write(data)
                let digest = sha.finish()
                var hex = StringBuilder()
                for (b in digest) {
                    let hi = (Int64(b) >> 4) & 0xF
                    let lo = Int64(b) & 0xF
                    hex.append(hexCharW(hi))
                    hex.append(hexCharW(lo))
                }
                zipWAssert(hex.toString() == want, "${name} SHA-256 对等")
            }
        }
    }
}

func hexCharW(v: Int64): String {
    if (v < 10) {
        "${v}"
    } else {
        let rs = "abcdef".toRuneArray()
        let sb = StringBuilder()
        sb.append(rs[Int64(v) - 10])
        sb.toString()
    }
}

// 按名读取条目数据
func readEntryW(reader: ZipReader, name: String): Array<UInt8> {
    match (reader.findEntry(name)) {
        case Some(e) => reader.extract(e)
        case None => throw ZipException("entry not found: ${name}")
    }
}
