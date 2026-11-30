package ppc_utils
import std.collection.ArrayList
import std.env.getVariable
import std.process.executeWithOutput
import std.sync.Mutex
import ppc_core.runCatching
import std.fs.{File, rename, exists, OpenMode}

/*
 * 文件读写与编码探测 —— 对齐 Python src/utils/files.py
 *
 * 编码候选链（与 Python 完全一致，顺序敏感）：
 *   utf-8, gb18030, gbk, gb2312, utf-16, utf-16-le, utf-16-be
 *
 * 实现策略差异（行为对等）：
 * - utf-8：String.fromUtf8 原生解码，探测时容忍尾部截断序列；
 * - utf-16 族：纯仓颉手工解码（BOM 判定 + 代理对 + 奇数尾字节容忍），
 *   与 Python codecs 增量解码器 final=False 语义一致；
 * - gb18030/gbk/gb2312：经 iconv(1) 子进程转换（仓颉无内置 GB 码表），
 *   探测前剥离可能截断的尾部前导字节以对齐 Python 的容忍语义。
 */

public let DEFAULT_ENCODING_FALLBACK: Array<String> =
    ["utf-8", "gb18030", "gbk", "gb2312", "utf-16", "utf-16-le", "utf-16-be"]

public const DEFAULT_ENCODING_DETECT_BUFFER: Int64 = 1024

public const BOM_CHAR: Rune = r'\u{FEFF}'

/// 可疑字符占比阈值：UTF-16 文本被单字节编码误判时 NUL 占比 ~50%，正常文本为 0
const SUSPICION_LIMIT: Float64 = 0.02

/// 探测结果：编码 + 字节大小
public struct QuickProbeResult {
    public let encoding: String
    public let size: Int64
    public init(encoding: String, size: Int64) {
        this.encoding = encoding
        this.size = size
    }
}

/// 读文本结果：文本 + 实际编码
public struct TextWithEncoding {
    public let text: String
    public let encoding: String
    public init(text: String, encoding: String) {
        this.text = text
        this.encoding = encoding
    }
}

// ---------------------------------------------------------------------------
// 可疑字符检测
// ---------------------------------------------------------------------------

/// 返回可疑字符占比（0..1）：NUL、除 \t\n\r 外的 C0 控制符、U+FFFD、私用区
func decodeSuspicion(text: String): Float64 {
    if (text.isEmpty()) {
        return 0.0
    }
    var suspicious = 0
    let runes = text.toRuneArray()
    for (r in runes) {
        let u = UInt32(r)
        if (u <= 0x1Fu32 && u != 0x09u32 && u != 0x0Au32 && u != 0x0Du32) {
            suspicious += 1
        } else if (u == 0xFFFDu32) {
            suspicious += 1
        } else if (u >= 0xE000u32 && u <= 0xF8FFu32) {
            suspicious += 1
        }
    }
    return Float64(suspicious) / Float64(runes.size)
}

// ---------------------------------------------------------------------------
// 尾部截断容忍
// ---------------------------------------------------------------------------

/// UTF-8：剥离尾部可能不完整的序列（探测缓冲专用）
func trimUtf8Tail(b: Array<UInt8>): Array<UInt8> {
    let n = b.size
    if (n == 0) {
        return b
    }
    let last = b[n - 1]
    if (last < 0x80u8) {
        return b // ASCII 结尾，完整
    }
    if (last >= 0xC0u8) {
        // 尾字节是前导字节且无后续 → 剥掉
        return sliceBytes(b, 0, n - 1)
    }
    // 尾部是续字节（0x80-0xBF）：回溯找前导
    var k = 1
    while (k < 4 && k < n) {
        let c = b[n - 1 - k]
        if (c >= 0xC0u8) {
            // 前导声明的长度
            let expect = if (c >= 0xF0u8) {
                4
            } else if (c >= 0xE0u8) {
                3
            } else {
                2
            }
            if (k + 1 < expect) {
                // 序列不完整 → 从前导处截断
                return sliceBytes(b, 0, n - 1 - k)
            }
            return b
        }
        if (c < 0x80u8) {
            // ASCII 后直接跟续字节（非法）→ 保守剥掉尾部续字节
            return sliceBytes(b, 0, n - k)
        }
        k += 1
    }
    return sliceBytes(b, 0, n - k)
}

/// GB 族：尾部 >= 0x80 的连续字节可能是截断的前导 → 剥掉（至多 3 字节）
func trimGbTail(b: Array<UInt8>): Array<UInt8> {
    let n = b.size
    var cut = 0
    while (cut < 3 && cut < n) {
        if (b[n - 1 - cut] >= 0x80u8) {
            cut += 1
        } else {
            break
        }
    }
    if (cut == 0) {
        return b
    }
    return sliceBytes(b, 0, n - cut)
}

func sliceBytes(b: Array<UInt8>, start: Int64, end: Int64): Array<UInt8> {
    let n = end - start
    if (n <= 0) {
        return Array<UInt8>(0, repeat: 0u8)
    }
    let out = Array<UInt8>(n, repeat: 0u8)
    for (i in 0..n) {
        out[i] = b[start + i]
    }
    return out
}

// ---------------------------------------------------------------------------
// 解码器
// ---------------------------------------------------------------------------

/// 纯仓颉 UTF-16 解码。要求 littleEndian 指明字节序（BOM 已由调用方处理）。
/// 返回 None 表示非法（未配对代理等）。奇数尾字节静默丢弃（截断容忍）。
func decodeUtf16(b: Array<UInt8>, littleEndian: Bool): ?String {
    var units = ArrayList<UInt16>([])
    var i = 0
    let n = b.size
    while (i + 1 < n) {
        let u = if (littleEndian) {
            UInt16(b[i]) | (UInt16(b[i + 1]) << 8)
        } else {
            (UInt16(b[i]) << 8) | UInt16(b[i + 1])
        }
        units.add(u)
        i += 2
    }
    // 奇数尾字节：丢弃（对齐 Python final=False 容忍）
    var sb = StringBuilder()
    var j = 0
    let m = units.size
    while (j < m) {
        let u = units[j]
        if (u >= 0xD800u16 && u <= 0xDBFFu16) {
            if (j + 1 >= m) {
                return None // 代理对被截断在缓冲末尾：探测场景应容忍——调用方处理
            }
            let lo = units[j + 1]
            if (!(lo >= 0xDC00u16 && lo <= 0xDFFFu16)) {
                return None // 未配对低位代理 → 非法
            }
            let cp = 0x10000u32 + ((UInt32(u) - 0xD800u32) << 10) + (UInt32(lo) - 0xDC00u32)
            sb.append(Rune(cp))
            j += 2
        } else if (u >= 0xDC00u16 && u <= 0xDFFFu16) {
            return None // 孤立低位代理 → 非法
        } else {
            sb.append(Rune(UInt32(u)))
            j += 1
        }
    }
    return Some(sb.toString())
}

/// 代理对在探测缓冲尾部截断：视为"尾部不完整"而非非法（对齐增量解码器语义）
func decodeUtf16Lenient(b: Array<UInt8>, littleEndian: Bool): ?String {
    let n = b.size
    // 高位代理恰在末尾 → 剥掉最后一个码元重试
    if (n >= 2) {
        let lastU = if (littleEndian) {
            UInt16(b[n - 2]) | (UInt16(b[n - 1]) << 8)
        } else {
            (UInt16(b[n - 2]) << 8) | UInt16(b[n - 1])
        }
        if (lastU >= 0xD800u16 && lastU <= 0xDBFFu16) {
            return decodeUtf16(sliceBytes(b, 0, n - 2), littleEndian)
        }
    }
    return decodeUtf16(b, littleEndian)
}

/// iconv(1) 转换（GB 族专用）。失败返回 None。
let iconvSeq = IconvSeq()

class IconvSeq {
    let mtx = Mutex()
    var counter = 0

    func next(): Int64 {
        synchronized (mtx) {
            counter += 1
            return Int64(counter)
        }
    }
}

func iconvConvert(b: Array<UInt8>, fromCode: String): ?String {
    let seq = iconvSeq.next()
    let tmpDir = if (let Some(t) <- getVariable("TMPDIR")) { t } else { "/tmp" }
    let pid = readSelfPid()
    let tmpPath = normalizePath("${tmpDir}/ppc-iconv-${pid}-${seq}")
    let w = runCatching {
        File.writeTo(tmpPath, b)
        return 0
    }
    match (w) {
        case Ok(_) => ()
        case _ => return None
    }
    // 无论成败都清理临时文件
    let conv = runCatching {
        let res = executeWithOutput("iconv", ["-f", fromCode, "-t", "UTF-8", tmpPath])
        deleteFileQuietly(tmpPath)
        return res
    }
    match (conv) {
        case Ok((code, out, _)) =>
            if (code != 0) {
                return None
            }
            let txt = runCatching {
                return String.fromUtf8(out)
            }
            match (txt) {
                case Ok(s) => return Some(s)
                case _ => return None
            }
        case _ =>
            deleteFileQuietly(tmpPath)
            return None
    }
}

func readSelfPid(): Int64 {
    if (let Some(stat) <- readTextFileQuietly("/proc/self/stat")) {
        match (stat.indexOf(" ")) {
            case Some(idx) =>
                if (idx > 0) {
                    let pidStr = stat[0..idx]
                    match (parseI64(pidStr)) {
                        case Some(pid) => return pid
                        case None => ()
                    }
                }
            case None => ()
        }
    }
    return 0
}

/// 核心解码入口：bytes → UTF-8 文本。探测截断容忍由 tolerant 控制。
/// 返回 None 表示解码失败（非法序列）。
public func convertBytesToUtf8(b: Array<UInt8>, encoding: String, tolerant!: Bool = false): ?String {
    let enc = encoding.toAsciiLower()
    if (enc == "utf-8" || enc == "utf8") {
        let data = if (tolerant) { trimUtf8Tail(b) } else { b }
        let r = runCatching {
            return String.fromUtf8(data)
        }
        match (r) {
            case Ok(s) => return Some(s)
            case _ => return None
        }
    }
    if (enc == "utf-16" || enc == "utf16") {
        // Python utf-16 编解码器要求 BOM
        if (b.size >= 2) {
            if (b[0] == 0xFFu8 && b[1] == 0xFEu8) {
                return decodeU16(sliceBytes(b, 2, b.size), true, tolerant)
            }
            if (b[0] == 0xFEu8 && b[1] == 0xFFu8) {
                return decodeU16(sliceBytes(b, 2, b.size), false, tolerant)
            }
        }
        return None // 无 BOM → Python 语义下报错
    }
    if (enc == "utf-16-le" || enc == "utf-16le") {
        return decodeU16(b, true, tolerant)
    }
    if (enc == "utf-16-be" || enc == "utf-16be") {
        return decodeU16(b, false, tolerant)
    }
    if (enc == "gb18030" || enc == "gbk" || enc == "gb2312") {
        let data = if (tolerant) { trimGbTail(b) } else { b }
        // F-3：内置 GB 表解码（跨平台、零子进程依赖，Windows 可用）。
        // 不以系统 iconv 作 fallback —— 两者语义不等价（GNU iconv 的 gbk
        // 接受 0x80→€，Python codecs 拒绝；黄金对拍以 Python 为准绳）。
        // gbk/gb2312 拒绝四字节序列（Python 语义）。
        let allowFour = enc == "gb18030"
        return gbFamilyDecode(data, allowFour, tolerant)
    }
    return None
}

/// 内置 GB 族解码（F-3 主路径，对齐 Python codecs 语义）：
/// ASCII 直通；两字节查表；四字节线性（仅 gb18030）。
/// 非法序列：strict 返回 None；tolerant 以 U+FFFD 替换继续。
func gbFamilyDecode(b: Array<UInt8>, allowFourByte: Bool, tolerant: Bool): ?String {
    var sb = StringBuilder()
    var i = 0
    let n = b.size
    while (i < n) {
        let c = b[i]
        if (c < 0x80u8) {
            sb.append(runeFromCodePoint(UInt32(c)))
            i += 1
            continue
        }
        if (i + 1 < n) {
            match (gbTwoByteLookup(c, b[i + 1])) {
                case Some(r) =>
                    sb.append(r)
                    i += 2
                    continue
                case None => ()
            }
            if (allowFourByte && i + 3 < n) {
                match (gbFourByteLookup(c, b[i + 1], b[i + 2], b[i + 3])) {
                    case Some(r) =>
                        sb.append(r)
                        i += 4
                        continue
                    case None => ()
                }
            }
        }
        if (!tolerant) {
            return None
        }
        sb.append(runeFromCodePoint(0xFFFDu32))
        i += 1
    }
    return Some(sb.toString())
}

func decodeU16(b: Array<UInt8>, le: Bool, tolerant: Bool): ?String {
    if (tolerant) {
        return decodeUtf16Lenient(b, le)
    }
    return decodeUtf16(b, le)
}

/// 头部解码校验（对齐 Python _head_decodes）：能解码 && 可疑字符占比 <= 2%
func headDecodes(head: Array<UInt8>, encoding: String): Bool {
    match (convertBytesToUtf8(head, encoding, tolerant: true)) {
        case Some(text) => return decodeSuspicion(text) <= SUSPICION_LIMIT
        case None => return false
    }
}

// ---------------------------------------------------------------------------
// 公开 API
// ---------------------------------------------------------------------------

/// 去除文本开头的 BOM（U+FEFF）。仅剥首字符，正文中的 U+FEFF 保留。
public func stripBom(text: String): String {
    let ra = text.toRuneArray()
    if (ra.size > 0 && ra[0] == BOM_CHAR) {
        var sb = StringBuilder()
        for (i in 1..ra.size) {
            sb.append(ra[i])
        }
        return sb.toString()
    }
    return text
}

/// 单遍轻量探测：一次 stat + 头部读，返回 (编码, 字节数)。不做全文读取。
public func quickProbe(filePath: String, encodings!: ?Array<String> = None,
        detectBuffer!: Int64 = DEFAULT_ENCODING_DETECT_BUFFER): ?QuickProbeResult {
    let chain = match (encodings) {
        case Some(c) => c
        case None => DEFAULT_ENCODING_FALLBACK
    }
    let size = runCatching {
        let f = File(filePath, OpenMode.Read)
        let sz = f.info.size
        f.close()
        return sz
    }
    var fileSize: Int64 = 0
    match (size) {
        case Ok(v) => fileSize = v
        case _ => return None // 文件不存在/不可读
    }
    let readN = if (detectBuffer > 4) { detectBuffer } else { 4 }
    let head = readHeadBytes(filePath, readN)
    for (encoding in chain) {
        if (headDecodes(head, encoding)) {
            return Some(QuickProbeResult(encoding, fileSize))
        }
    }
    return Some(QuickProbeResult("", fileSize)) // 编码检测失败：编码为空串（对齐 Python None）
}

func readHeadBytes(path: String, n: Int64): Array<UInt8> {
    let r = runCatching {
        let f = File(path, OpenMode.Read)
        let buf = Array<UInt8>(n, repeat: 0u8)
        let got = f.read(buf)
        f.close()
        return sliceBytes(buf, 0, got)
    }
    match (r) {
        case Ok(b) => return b
        case _ => return Array<UInt8>(0, repeat: 0u8)
    }
}

/// 一次头部探测确定编码，再全量解码。返回 (已去 BOM 的文本, 编码)。
/// 全部候选失败时按首候选严格解码（失败上抛 IllegalArgumentException）。
public func readTextAuto(filePath: String, encodings!: ?Array<String> = None,
        detectBuffer!: Int64 = DEFAULT_ENCODING_DETECT_BUFFER): TextWithEncoding {
    let chain = match (encodings) {
        case Some(c) => c
        case None => DEFAULT_ENCODING_FALLBACK
    }
    var encoding = ""
    match (quickProbe(filePath, encodings: chain, detectBuffer: detectBuffer)) {
        case Some(probe) =>
            if (!probe.encoding.isEmpty()) {
                encoding = probe.encoding
            }
        case None => ()
    }
    if (encoding.isEmpty()) {
        encoding = if (chain.size > 0) { chain[0] } else { "utf-8" }
    }
    let bytes = File.readFrom(filePath)
    // 全量解码（严格模式）
    match (convertBytesToUtf8(bytes, encoding, tolerant: false)) {
        case Some(text) => return TextWithEncoding(stripBom(text), encoding)
        case None =>
            // 头部合法但正文非法（罕见）：按候选链重试
            for (candidate in chain) {
                if (candidate == encoding) {
                    continue
                }
                match (convertBytesToUtf8(bytes, candidate, tolerant: false)) {
                    case Some(text) => return TextWithEncoding(stripBom(text), candidate)
                    case None => continue
                }
            }
            throw IllegalArgumentException("cannot decode file ${filePath} with candidate chain")
    }
}

// ---------------------------------------------------------------------------
// 原子落盘
// ---------------------------------------------------------------------------

func partPath(path: String): String {
    return "${path}.part"
}

/// 原子写字节：同目录 .part + fsync + rename。失败时清理 .part 并上抛。
public func atomicWriteBytes(path: String, data: Array<UInt8>): String {
    let target = normalizePath(path)
    ensureDirectory(parentDir(target))
    let tmp = partPath(target)
    try {
        let f = File.create(tmp)
        f.write(data)
        f.flush()
        f.close()
        fsyncFileQuietly(tmp)
        rename(tmp, to: target, overwrite: true)
    } catch (e: Exception) {
        deleteFileQuietly(tmp)
        throw e
    }
    return target
}

/// 流式复制 + 原子落盘（.part + fsync + rename）。
public func atomicCopyFile(src: String, dst: String): String {
    let target = normalizePath(dst)
    ensureDirectory(parentDir(target))
    let tmp = partPath(target)
    try {
        let data = File.readFrom(normalizePath(src))
        let f = File.create(tmp)
        f.write(data)
        f.flush()
        f.close()
        fsyncFileQuietly(tmp)
        rename(tmp, to: target, overwrite: true)
    } catch (e: Exception) {
        deleteFileQuietly(tmp)
        throw e
    }
    return target
}
