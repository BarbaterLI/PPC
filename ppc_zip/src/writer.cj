package ppc_zip

/*
 * ZIP 写入器（M5 / T5.0）。
 *
 * 对齐计划：`ZipWriter（deflate/stored、CRC、路径校验）`，
 * 生成的 .ppcext 可被 Python zipfile 读取（golden 对拍验证）。
 *  - 条目写入：本地头 + 数据（deflate 优先；压缩无收益回退 stored——fallback 原则）
 *  - 中央目录 + EOCD（含 UTF-8 标志位 0x0800）
 *  - 目录条目（名尾 /、无数据）
 *  - 路径校验：拒绝绝对路径/.. 穿越/反斜杠
 */

import std.collection.ArrayList
import std.fs.File
import std.fs.removeIfExists
import std.io.ByteBuffer
import stdx.compress.zlib.*

// ============================ 写入器 ============================

public enum ZipMethodW {
    | StoredW
    | DeflateW
    | AutoW // 压缩无收益（≥ 原大小）时回退 stored

    public func methodCode(): UInt16 {
        match (this) {
            case StoredW => 0u16
            case DeflateW => 8u16
            case AutoW => 8u16
        }
    }
}

extend ZipMethodW <: Equatable<ZipMethodW> {
    public operator func ==(that: ZipMethodW): Bool {
        nameW(this) == nameW(that)
    }
}

func nameW(m: ZipMethodW): String {
    match (m) {
        case StoredW => "stored"
        case DeflateW => "deflate"
        case AutoW => "auto"
    }
}

public struct ZipWriterEntry {
    public let name: String
    public let method: UInt16
    public let crc32: UInt32
    public let compressedSize: Int64
    public let uncompressedSize: Int64
    public let localHeaderOffset: Int64

    init(name: String, method: UInt16, crc32: UInt32, compressedSize: Int64,
        uncompressedSize: Int64, localHeaderOffset: Int64) {
        this.name = name
        this.method = method
        this.crc32 = crc32
        this.compressedSize = compressedSize
        this.uncompressedSize = uncompressedSize
        this.localHeaderOffset = localHeaderOffset
    }
}

public class ZipWriter {
    private let outputPath: String
    private var file: ?File
    private var entries = ArrayList<ZipWriterEntry>()
    private var offset: Int64 = 0
    private let method: ZipMethodW

    public init(outputPath: String, method!: ZipMethodW = ZipMethodW.AutoW) {
        this.outputPath = outputPath
        this.method = method
        this.file = None
    }

    // 打开（覆盖已存在文件）
    public func open(): Unit {
        removeIfExists(this.outputPath)
        this.file = File.create(this.outputPath)
        this.offset = 0
    }

    private func writeBytes(d: Array<UInt8>): Unit {
        match (this.file) {
            case Some(f) =>
                f.write(d)
                this.offset += d.size
            case None => throw ZipException("writer not open")
        }
    }

    // ============================ 条目写入 ============================

    // 写入文件条目（deflate 优先，AutoW 无收益回退 stored）
    public func addEntry(name: String, data: Array<UInt8>): Unit {
        validateEntryNameForWrite(name)
        let crc = crc32(data)
        var methodCode = this.method.methodCode()
        var payload = data
        var stored = data
        if (this.method != ZipMethodW.StoredW) {
            stored = deflateRawW(data)
            if (this.method == ZipMethodW.AutoW && stored.size >= data.size) {
                methodCode = 0u16 // 无收益 → 回退 stored
            } else {
                payload = stored
                methodCode = 8u16
            }
        }
        let localOff = this.offset
        // 本地头：sig(4) ver(2) flag(2) method(2) time(2) date(2) crc(4)
        //         csize(4) usize(4) nlen(2) elen(2)
        let nameBytes = name.toArray()
        let flag = 0x0800u16 // UTF-8 名
        var header = ArrayList<UInt8>()
        appendU32(header, ZIP_LOCAL_SIG)
        appendU16(header, 20u16) // 版本 2.0
        appendU16(header, flag)
        appendU16(header, methodCode)
        appendU16(header, 0u16) // time（0 = 由读取方容忍）
        appendU16(header, 0x21u16) // date：1980-01-01
        appendU32(header, crc)
        appendU32(header, UInt32(payload.size))
        appendU32(header, UInt32(data.size))
        appendU16(header, UInt16(nameBytes.size))
        appendU16(header, 0u16)
        writeBytes(header.toArray())
        writeBytes(nameBytes)
        writeBytes(payload)
        this.entries.add(ZipWriterEntry(name, methodCode, crc, payload.size, data.size, localOff))
    }

    // 目录条目（名尾自动补 /）
    public func addDirectory(name: String): Unit {
        var n = name
        if (!n.endsWith("/")) {
            n = "${n}/"
        }
        validateEntryNameForWrite(n)
        let localOff = this.offset
        let nameBytes = n.toArray()
        var header = ArrayList<UInt8>()
        appendU32(header, ZIP_LOCAL_SIG)
        appendU16(header, 20u16)
        appendU16(header, 0x0800u16)
        appendU16(header, 0u16)
        appendU16(header, 0u16)
        appendU16(header, 0x21u16)
        appendU32(header, 0u32)
        appendU32(header, 0u32)
        appendU32(header, 0u32)
        appendU16(header, UInt16(nameBytes.size))
        appendU16(header, 0u16)
        writeBytes(header.toArray())
        writeBytes(nameBytes)
        this.entries.add(ZipWriterEntry(n, 0u16, 0u32, 0, 0, localOff))
    }

    // ============================ 收尾 ============================

    // 写中央目录 + EOCD 并关闭；返回条目数
    public func finish(): Int64 {
        let cdStart = this.offset
        for (e in this.entries) {
            let nameBytes = e.name.toArray()
            var cd = ArrayList<UInt8>()
            appendU32(cd, ZIP_CENTRAL_SIG)
            appendU16(cd, 0x0314u16) // 制作版本
            appendU16(cd, 20u16) // 读取版本
            appendU16(cd, 0x0800u16) // UTF-8
            appendU16(cd, e.method)
            appendU16(cd, 0u16)
            appendU16(cd, 0x21u16)
            appendU32(cd, e.crc32)
            appendU32(cd, UInt32(e.compressedSize))
            appendU32(cd, UInt32(e.uncompressedSize))
            appendU16(cd, UInt16(nameBytes.size))
            appendU16(cd, 0u16) // extra len
            appendU16(cd, 0u16) // comment len
            appendU16(cd, 0u16) // disk start
            appendU16(cd, 0u16) // internal attrs
            appendU32(cd, if (e.name.endsWith("/")) { 0x10u32 } else { 0u32 }) // 目录属性
            appendU32(cd, UInt32(e.localHeaderOffset))
            writeBytes(cd.toArray())
            writeBytes(nameBytes)
        }
        let cdSize = this.offset - cdStart
        // EOCD：sig(4) disk(2) cdDisk(2) nDisk(2) nTotal(2) cdSize(4) cdOff(4) clen(2)
        var eocd = ArrayList<UInt8>()
        appendU32(eocd, ZIP_EOCD_SIG)
        appendU16(eocd, 0u16)
        appendU16(eocd, 0u16)
        appendU16(eocd, UInt16(this.entries.size))
        appendU16(eocd, UInt16(this.entries.size))
        appendU32(eocd, UInt32(cdSize))
        appendU32(eocd, UInt32(cdStart))
        appendU16(eocd, 0u16)
        writeBytes(eocd.toArray())
        let count = this.entries.size
        match (this.file) {
            case Some(f) =>
                f.close()
                this.file = None
            case None => ()
        }
        this.entries.clear()
        count
    }

    // 便捷：单调用写完整个 zip
    public static func writeAll(outputPath: String, items: Array<(String, Array<UInt8>)>,
        method!: ZipMethodW = ZipMethodW.AutoW): Int64 {
        let w = ZipWriter(outputPath, method: method)
        w.open()
        for ((name, data) in items) {
            w.addEntry(name, data)
        }
        w.finish()
    }
}

// ============================ 校验与辅助 ============================

// 写侧路径校验（对齐读侧 validateEntryName 语义）
public func validateEntryNameForWrite(name: String): Unit {
    if (name.size == 0) {
        throw ZipException("entry name 不能为空")
    }
    if (name.startsWith("/") || name.startsWith("\\")) {
        throw ZipException("拒绝绝对路径: ${name}")
    }
    if (name.contains("\\")) {
        throw ZipException("拒绝反斜杠分隔: ${name}")
    }
    let rs = name.toRuneArray()
    var depth = 0
    var seg = StringBuilder()
    for (r in rs) {
        if (r == r'/') {
            if (seg.toString() == "..") {
                depth -= 1
                if (depth < 0) {
                    throw ZipException("拒绝路径穿越: ${name}")
                }
            } else if (seg.toString() != "." && seg.toString().size > 0) {
                depth += 1
            }
            seg = StringBuilder()
        } else {
            seg.append(r)
        }
    }
    if (seg.toString() == "..") {
        throw ZipException("拒绝路径穿越: ${name}")
    }
    // 盘符形式（C:）
    if (name.contains(":")) {
        throw ZipException("拒绝盘符路径: ${name}")
    }
}

func appendU16(list: ArrayList<UInt8>, v: UInt16): Unit {
    list.add(UInt8(v & 0xFFu16))
    list.add(UInt8((v >> 8) & 0xFFu16))
}

func appendU32(list: ArrayList<UInt8>, v: UInt32): Unit {
    list.add(UInt8(v & 0xFFu32))
    list.add(UInt8((v >> 8) & 0xFFu32))
    list.add(UInt8((v >> 16) & 0xFFu32))
    list.add(UInt8((v >> 24) & 0xFFu32))
}

// deflate 原生压缩（zlib raw deflate，供 method 8 数据段）
func deflateRawW(src: Array<UInt8>): Array<UInt8> {
    let sink = ByteBuffer()
    let enc = CompressOutputStream(sink, wrap: DeflateFormat)
    try {
        enc.write(src)
    } finally {
        enc.close()
    }
    let out = ArrayList<UInt8>(1024)
    let buf = Array<UInt8>(4096, repeat: 0u8)
    var n = sink.read(buf)
    while (n > 0) {
        var i = 0
        while (i < n) {
            out.add(buf[i])
            i += 1
        }
        n = sink.read(buf)
    }
    out.toArray()
}
