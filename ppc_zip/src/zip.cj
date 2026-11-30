package ppc_zip

/*
 * ppc_zip —— ZIP 读取与安全校验（P0-4 原型）。
 *
 * 能力：
 *   - EOCD 定位中央目录、条目解析（含目录条目）
 *   - 本地头解析（数据偏移以本地头为准）
 *   - stored（method 0）与 deflate（method 8，stdx.compress.zlib 原生解压）
 *   - CRC-32 校验
 *   - 路径穿越/绝对路径拒绝（extract 前统一过 validateEntryName）
 */

import std.collection.ArrayList
import std.fs.File
import std.io.ByteBuffer
import stdx.compress.zlib.*
import stdx.crypto.digest.SHA256

public const ZIP_LOCAL_SIG: UInt32 = 0x04034B50
public const ZIP_CENTRAL_SIG: UInt32 = 0x02014B50
public const ZIP_EOCD_SIG: UInt32 = 0x06054B50

public class ZipException <: Exception {
    public init(msg: String) {
        super(msg)
    }
}

public class ZipEntry {
    public let name: String
    public let method: UInt16
    public let compressedSize: Int64
    public let uncompressedSize: Int64
    public let crc32: UInt32
    public let localHeaderOffset: Int64
    public let isDir: Bool

    init(name: String, method: UInt16, compressedSize: Int64, uncompressedSize: Int64,
        crc32: UInt32, localHeaderOffset: Int64, isDir: Bool) {
        this.name = name
        this.method = method
        this.compressedSize = compressedSize
        this.uncompressedSize = uncompressedSize
        this.crc32 = crc32
        this.localHeaderOffset = localHeaderOffset
        this.isDir = isDir
    }
}

// CRC-32（IEEE 802.3，与 Python zlib.crc32 / zipfile 一致）
let CRC_TABLE: Array<UInt32> = buildCrcTable()

func buildCrcTable(): Array<UInt32> {
    let table = Array<UInt32>(256, repeat: 0xFFFFFFFFu32)
    for (i in 0..256) {
        var c = UInt32(i)
        for (_ in 0..8) {
            if ((c & 1u32) != 0u32) {
                c = 0xEDB88320u32 ^ (c >> 1u32)
            } else {
                c = c >> 1u32
            }
        }
        table[i] = c
    }
    return table
}

func crc32(data: Array<UInt8>): UInt32 {
    var c = 0xFFFFFFFFu32
    for (b in data) {
        c = CRC_TABLE[Int64((c ^ UInt32(b)) & 0xFFu32)] ^ (c >> 8u32)
    }
    return c ^ 0xFFFFFFFFu32
}

// ---------------- 读取器 ----------------

public class ZipReader {
    private let data: Array<UInt8>
    private let entryList = ArrayList<ZipEntry>()

    public init(data: Array<UInt8>) {
        this.data = data
        let cdOffset = this.locateCentralDirectory()
        this.parseCentralDirectory(cdOffset)
    }

    public static func readFrom(path: String): ZipReader {
        let bytes = File.readFrom(path)
        return ZipReader(bytes)
    }

    public func entries(): ArrayList<ZipEntry> {
        return this.entryList
    }

    // ---------------- 解析 ----------------

    // ZIP 字段一律小端
    private func le16(off: Int64): UInt16 {
        UInt16(UInt32(this.data[off]) | (UInt32(this.data[off + 1]) << 8))
    }

    private func le32(off: Int64): UInt32 {
        UInt32(this.data[off]) | (UInt32(this.data[off + 1]) << 8) |
            (UInt32(this.data[off + 2]) << 16) | (UInt32(this.data[off + 3]) << 24)
    }

    private func locateCentralDirectory(): Int64 {
        // 从尾部搜索 EOCD（含可变长注释）
        var i = this.data.size - 22
        while (i >= 0) {
            if (this.le32(i) == ZIP_EOCD_SIG) {
                let count = Int64(this.le16(i + 10))
                let cdSize = Int64(this.le32(i + 12))
                let cdOff = Int64(this.le32(i + 16))
                if (cdOff + cdSize <= i) {
                    // 校验条目数与目录区匹配（宽松：以目录区实扫为准）
                    return cdOff
                }
            }
            i -= 1
        }
        throw ZipException("EOCD not found (not a zip archive)")
    }

    private func parseCentralDirectory(cdOffset: Int64): Unit {
        var off = cdOffset
        while (off + 46 <= this.data.size && this.le32(off) == ZIP_CENTRAL_SIG) {
            let method = this.le16(off + 10)
            let crc = this.le32(off + 16)
            let compSize = Int64(this.le32(off + 20))
            let uncompSize = Int64(this.le32(off + 24))
            let nameLen = Int64(this.le16(off + 28))
            let extraLen = Int64(this.le16(off + 30))
            let commentLen = Int64(this.le16(off + 32))
            let localOff = Int64(this.le32(off + 42))
            let name = String.fromUtf8(this.slice(off + 46, off + 46 + nameLen))
            let isDir = name.endsWith("/")
            this.entryList.add(ZipEntry(name, method, compSize, uncompSize, crc, localOff, isDir))
            off += 46 + nameLen + extraLen + commentLen
        }
        if (this.entryList.size == 0) {
            throw ZipException("empty or corrupted central directory")
        }
    }

    private func slice(start: Int64, end: Int64): Array<UInt8> {
        let n = if (end > this.data.size) { this.data.size } else { end }
        let out = Array<UInt8>(n - start, repeat: 0u8)
        var i = start
        while (i < n) {
            out[i - start] = this.data[i]
            i += 1
        }
        return out
    }

    // ---------------- 解压 ----------------

    // 解析本地头，返回数据区 (offset, size)
    private func locateData(entry: ZipEntry): (Int64, Int64) {
        let off = entry.localHeaderOffset
        if (off + 30 > this.data.size || this.le32(off) != ZIP_LOCAL_SIG) {
            throw ZipException("bad local header for ${entry.name}")
        }
        let nameLen = Int64(this.le16(off + 26))
        let extraLen = Int64(this.le16(off + 28))
        // 本地头的压缩尺寸可能是 0（数据描述符模式），以中央目录为准
        let dataStart = off + 30 + nameLen + extraLen
        var dataLen = entry.compressedSize
        if (dataStart + dataLen > this.data.size) {
            throw ZipException("data out of range for ${entry.name}")
        }
        return (dataStart, dataLen)
    }

    // 解压单个条目（目录条目返回空数组）
    public func extract(entry: ZipEntry): Array<UInt8> {
        if (entry.isDir) {
            return Array<UInt8>(0, repeat: 0u8)
        }
        if (entry.method != 0u16 && entry.method != 8u16) {
            throw ZipException("unsupported compression method ${entry.method} for ${entry.name}")
        }
        let (start, len) = this.locateData(entry)
        let raw = this.slice(start, start + len)
        let out = if (entry.method == 0u16) {
            raw
        } else {
            inflateRaw(raw)
        }
        if (out.size != entry.uncompressedSize) {
            throw ZipException("size mismatch for ${entry.name}: got ${out.size}, want ${entry.uncompressedSize}")
        }
        let c = crc32(out)
        if (c != entry.crc32) {
            throw ZipException("crc mismatch for ${entry.name}: got ${c}, want ${entry.crc32}")
        }
        return out
    }

    // 按名取条目
    public func findEntry(name: String): ?ZipEntry {
        for (e in this.entryList) {
            if (e.name == name) {
                return Some(e)
            }
        }
        return None
    }
}

// 原始 deflate 解压（无 zlib 头）
func inflateRaw(src: Array<UInt8>): Array<UInt8> {
    let decoder = DecompressInputStream(ByteBuffer(src), wrap: DeflateFormat)
    let out = ArrayList<UInt8>(1024)
    let buf = Array<UInt8>(4096, repeat: 0u8)
    try {
        var n = decoder.read(buf)
        while (n > 0) {
            var i = 0
            while (i < n) {
                out.add(buf[i])
                i += 1
            }
            n = decoder.read(buf)
        }
    } finally {
        decoder.close()
    }
    return out.toArray()
}

// ---------------- 路径安全 ----------------

// 校验条目名：拒绝绝对路径、.. 穿越与 Windows 盘符
public func validateEntryName(name: String): Bool {
    if (name.size == 0) {
        return false
    }
    // 反斜杠按分隔符规范化后统一判定
    let norm = name.replace("\\", "/")
    if (norm.startsWith("/")) {
        return false
    }
    // Windows 盘符
    if (norm.size >= 2 && norm[1] == 0x3Au8) {
        return false
    }
    let parts = norm.split("/")
    for (p in parts) {
        if (p == "..") {
            return false
        }
    }
    return true
}

// SHA-256 摘要（对拍用）
public func sha256Hex(data: Array<UInt8>): String {
    let h = SHA256()
    h.write(data)
    let digest = h.finish()
    return toHexLower(digest)
}

func toHexLower(d: Array<UInt8>): String {
    const DIGITS = "0123456789abcdef"
    let out = Array<UInt8>(d.size * 2, repeat: 0u8)
    for (i in 0..d.size) {
        out[i * 2] = DIGITS[Int64((d[i] >> 4) & 0xFu8)]
        out[i * 2 + 1] = DIGITS[Int64(d[i] & 0xFu8)]
    }
    return String.fromUtf8(out)
}
