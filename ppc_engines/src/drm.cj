package ppc_engines

import std.collection.ArrayList
import std.convert.Parsable
import std.math.fmod
import std.sync.ReentrantMutex
import std.time.DateTime

/*
 * DRM v2 —— Sec-MS-GEC 令牌生成（微软变体 SHA-256 + CS64 复合摘要）。
 *
 * 逐字节对齐 Python 参照实现 PPC/src/engines/edge_tts/drm.py
 * （其自述逐字节取自上游 edge-tts 7.3.1）。注意：sha256Digest
 * **不是** FIPS 标准 SHA-256（常量表与初始状态均为微软私有变体），
 * 严禁用标准库摘要替换；回归由黄金向量锁住。
 *
 * v2 token 形如 ``<16 hex CS64>-<64 hex 变体SHA256>``（共 81 字符）。
 */

const WIN_EPOCH_F: Float64 = 11644473600.0

public const DRM_TRUSTED_CLIENT_TOKEN = "6A5AA1D4EAFF4E9FB37E23D68491D6F4"

// ---- 变体 SHA-256 常量表（与 Python 逐值一致） ----

let SHA256_INITIAL: Array<UInt32> = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
]

let SHA256_STATE: Array<UInt32> = [
    0xFD9FBEA2, 0x91243CE7, 0xBE499094, 0xCD2E1E0A,
    0x6C006F49, 0x04BD35AB, 0xFEB0A7E4, 0x03EFFBD2,
]

let SHA256_SCHEDULE: Array<UInt32> = [
    0xEB24BF9E, 0x1558691F, 0xA0C09EE2, 0x0CFA32BA,
    0xA622EE8C, 0xD1DD9491, 0xC0DD25A0, 0xF9E70AB6,
    0xF0C31573, 0x7058CE4E, 0x7188E606, 0x00E5AB33,
    0xD258B060, 0x72766564,
]

let SHA256_K: Array<UInt32> = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5,
    0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3,
    0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC,
    0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7,
    0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13,
    0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3,
    0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5,
    0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208,
    0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
]

const SHA256_ADJUSTMENT: UInt32 = 0xC9DC06A7
const SIGMA0_ADJUSTMENT: UInt32 = 0x059C0B80
const SIGMA1_ADJUSTMENT: UInt32 = 0x000B92C0

// K' = K，但 K[14] 替换为 ADJUSTMENT
let SHA256_BLOCK_CONSTANTS: Array<UInt32> = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5,
    0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3,
    0x72BE5D74, 0x80DEB1FE, 0xC9DC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC,
    0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7,
    0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13,
    0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3,
    0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5,
    0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208,
    0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
]

let CS64_COEFFICIENTS: Array<(UInt32, UInt32)> = [
    (0xE82E91B1, 0xB32700D0), (0x44DE24C6, 0x88DFF51D),
    (0x3BEB65BC, 0x29514038), (0xC89C5933, 0xB328CBDF),
    (0x8D1EC211, 0xD405B4D5), (0x314EF5D5, 0x26E55F3C),
    (0xE92491B1, 0x607801C6), (0xF0A5B9D5, 0x82B2C1FB),
    (0x06064CF3, 0xFA51A3DA), (0xDA79FA60, 0x207CC464),
    (0xBED20560, 0x3C3C74F3), (0x89F9C9F8, 0xD2D14B61),
    (0x35FA38C6, 0xBB04A2C1), (0xCB49E3C6, 0xC5626167),
]

const CS64_FACTOR: UInt32 = 0x82893933
const CS64_ADJUSTMENT0: UInt32 = 0xF2F90B1A
const CS64_ADJUSTMENT1: UInt32 = 0x0B1A0000

// ---- 小/大 Sigma（标准 SHA-256 位函数） ----

func smallSigma0(x: UInt32): UInt32 {
    rotr32(x, 7u32) ^ rotr32(x, 18u32) ^ (x >> 3u32)
}

func smallSigma1(x: UInt32): UInt32 {
    rotr32(x, 17u32) ^ rotr32(x, 19u32) ^ (x >> 10u32)
}

func bigSigma0(x: UInt32): UInt32 {
    rotr32(x, 2u32) ^ rotr32(x, 13u32) ^ rotr32(x, 22u32)
}

func bigSigma1(x: UInt32): UInt32 {
    rotr32(x, 6u32) ^ rotr32(x, 11u32) ^ rotr32(x, 25u32)
}

// ---- SHA-256 轮函数（标准方程；firstRound=14 时用替换常量表） ----

func sha256Rounds(state: Array<UInt32>, words: Array<UInt32>, firstRound: Int64): Array<UInt32> {
    var a = state[0]
    var b = state[1]
    var c = state[2]
    var d = state[3]
    var e = state[4]
    var f = state[5]
    var g = state[6]
    var h = state[7]
    let constants = if (firstRound == 14) { SHA256_BLOCK_CONSTANTS } else { SHA256_K }
    var i = firstRound
    while (i < 64) {
        // t1 = h + Σ1(e) + Ch(e,f,g) + K[i] + W[i]
        let ch = (e & f) ^ ((!e) & g)
        let t1 = ad(ad(ad(ad(h, bigSigma1(e)), ch), constants[i]), words[i])
        // t2 = Σ0(a) + Maj(a,b,c)
        let maj = (a & b) ^ (a & c) ^ (b & c)
        let t2 = ad(bigSigma0(a), maj)
        h = g
        g = f
        f = e
        e = ad(d, t1)
        d = c
        c = b
        b = a
        a = ad(t1, t2)
        i += 1
    }
    return [a, b, c, d, e, f, g, h]
}

// 消息调度扩展（从 firstWord 起原地追加至 64 词）
func expandSchedule(words: ArrayList<UInt32>, firstWord: Int64): Unit {
    var i = firstWord
    while (i < 64) {
        let x = words[i - 2]
        let y = words[i - 15]
        words.add(ad(ad(smallSigma1(x), words[i - 7]), ad(smallSigma0(y), words[i - 16])))
        i += 1
    }
}

// 变体 SHA-256 的自定义初始状态：由数据前 7 字节派生
func sha256Init(data7: Array<UInt8>): Array<UInt32> {
    let words = ArrayList<UInt32>()
    for (_ in 0..14) {
        words.add(0u32)
    }
    // words[14] = 前 3 字节大端；words[15] = 后 4 字节大端
    words.add((UInt32(data7[0]) << 16) | (UInt32(data7[1]) << 8) | UInt32(data7[2]))
    words.add((UInt32(data7[3]) << 24) | (UInt32(data7[4]) << 16) | (UInt32(data7[5]) << 8) | UInt32(data7[6]))
    var index = 16
    while (index < 30) {
        var value = SHA256_SCHEDULE[index - 16]
        // index - 2 >= 14 在此区间恒真
        if (index == 16) {
            value = ad(value, smallSigma1(words[14]) ^ SIGMA1_ADJUSTMENT)
        } else {
            value = ad(value, smallSigma1(words[index - 2]))
        }
        if (index - 7 >= 14) {
            value = ad(value, words[index - 7])
        }
        if (index - 15 >= 14) {
            if (index == 29) {
                value = ad(value, smallSigma0(words[14]) ^ SIGMA0_ADJUSTMENT)
            } else {
                value = ad(value, smallSigma0(words[index - 15]))
            }
        }
        words.add(value)
        index += 1
    }
    // words[30]：含负数中间量（ADJUSTMENT - K[14] < 0），经 Int64 再掩码
    let w30 = Int64(smallSigma1(words[28])) + Int64(words[23]) + Int64(smallSigma0(words[15])) +
        Int64(words[14]) + Int64(SHA256_ADJUSTMENT) - Int64(SHA256_K[14])
    let w30Masked = ((w30 % 4294967296) + 4294967296) % 4294967296
    words.add(UInt32(w30Masked))
    expandSchedule(words, 31)
    let working = sha256Rounds(SHA256_STATE, words.toArray(), 14)
    let out = Array<UInt32>(8, repeat: 0u32)
    for (i in 0..8) {
        out[i] = ad(SHA256_INITIAL[i], working[i])
    }
    return out
}

// 变体 SHA-256 摘要（要求输入 ≥ 7 字节）
public func sha256Digest(data: Array<UInt8>): Array<UInt8> {
    if (data.size < 7) {
        throw IllegalArgumentException("Token salt must contain at least seven bytes")
    }
    let length = 57 + data.size
    // padded = data[7:] + 0x80 + 0x00*((55-length)%64) + be64(length*8)
    let padZeros = (((55 - length) % 64) + 64) % 64
    let padded = ArrayList<UInt8>()
    var i = 7
    while (i < data.size) {
        padded.add(data[i])
        i += 1
    }
    padded.add(0x80u8)
    for (_ in 0..padZeros) {
        padded.add(0u8)
    }
    for (b in putBe64(UInt64(length) * 8u64)) {
        padded.add(b)
    }
    var state = sha256Init(byteSlice(data, 0, 7))
    let buf = padded.toArray()
    var off = 0
    while (off < buf.size) {
        let words = ArrayList<UInt32>()
        var w = 0
        while (w < 16) {
            words.add(beU32(buf, off + w * 4))
            w += 1
        }
        expandSchedule(words, 16)
        let working = sha256Rounds(state, words.toArray(), 0)
        for (k in 0..8) {
            state[k] = ad(state[k], working[k])
        }
        off += 64
    }
    let out = Array<UInt8>(32, repeat: 0u8)
    for (k in 0..8) {
        let be = putBe32(state[k])
        out[k * 4] = be[0]
        out[k * 4 + 1] = be[1]
        out[k * 4 + 2] = be[2]
        out[k * 4 + 3] = be[3]
    }
    return out
}

// 数据 → 小端 32 位词（前补 0 字节、补齐 4 倍长、词数为偶）
func wordsLe4Even(data: Array<UInt8>): Array<UInt32> {
    let total = data.size + 1
    let pad = (4 - total % 4) % 4
    let bufLen = total + pad
    let buf = Array<UInt8>(bufLen, repeat: 0u8)
    var i = 0
    while (i < data.size) {
        buf[i + 1] = data[i]
        i += 1
    }
    let wordCount = bufLen / 4
    var words = ArrayList<UInt32>()
    var w = 0
    while (w < wordCount) {
        words.add(leU32(buf, w * 4))
        w += 1
    }
    if (words.size % 2 == 1) {
        words.add(0u32)
    }
    return words.toArray()
}

// CS64 混合摘要：返回 (swapLast^state, swapAcc^acc) 两个 32 位词
func cs64Digest(data: Array<UInt8>, digest: Array<UInt8>): (UInt32, UInt32) {
    var keyA = leU32(digest, 0) | 1u32
    var keyB = leU32(digest, 4) | 1u32
    let factorA = mu(keyA, CS64_FACTOR)
    let factorB = mu(keyB, CS64_FACTOR)
    let terms = ArrayList<UInt32>()
    let offsets = ArrayList<UInt32>()
    for (i in 0..14) {
        let (coef, off) = CS64_COEFFICIENTS[i]
        terms.add(mu(coef, if (i % 2 == 0) { factorA } else { factorB }))
        offsets.add(off)
    }
    let words = wordsLe4Even(data)
    for (index in 0..words.size) {
        let word = words[index]
        var term = mu(word, if (index % 2 == 0) { keyA } else { keyB })
        var offset = mu(rol16(word), if (index % 2 == 0) { 0xEF0569FBu32 } else { 0xC31713DBu32 })
        if (index == 0) {
            term = ad(term, mu(CS64_ADJUSTMENT0, factorA))
            offset = ad(offset, CS64_ADJUSTMENT1)
        }
        terms.add(term)
        offsets.add(offset)
    }
    var swapAcc = 0u32
    var swapLast = 0u32
    var st = 0u32
    var acc = 0u32
    var i = 0
    while (i < terms.size) {
        let x = terms[i]
        let y = terms[i + 1]
        var t = rol16(ad(offsets[i], x))
        var q = mu(t, 0x76F50F34u32)
        swapAcc = ad(swapAcc, ad(mu(rol16(q), 0xC3EFEA97u32), q))
        t = rol16(ad(offsets[i + 1], y))
        q = mu(t, 0x1881CE3Cu32)
        swapLast = ad(mu(rol16(q), 0x35BD1EC9u32), q)
        swapAcc = ad(swapAcc, swapLast)
        st = mu(st, keyA)
        st = ad(st, x)
        st = mu(rol16(st), 0xCF98B111u32)
        st = mu(rol16(st), 0x87085B9Fu32)
        st = mu(rol16(st), 0x12CEB96Du32)
        st = mu(rol16(st), 0x257E1D83u32)
        acc = ad(acc, st)
        t = mu(st, keyB)
        t = ad(t, y)
        t = mu(rol16(t), 0xA27416F5u32)
        t = mu(rol16(t), 0xD38396FFu32)
        st = mu(rol16(mu(rol16(t), 0x7C932B89u32)), 0xBFA49F69u32)
        acc = ad(acc, st)
        i += 2
    }
    return (swapLast ^ st, swapAcc ^ acc)
}

// token 哈希：返回 (16 hex CS64, 64 hex 变体SHA256)，均大写
public func tokenHash(data: Array<UInt8>): (String, String) {
    let digest = sha256Digest(data)
    let (c0, c1) = cs64Digest(data, digest)
    var cs64Bytes = putLe32(c0).concat(putLe32(c1))
    return (toHexUpper(cs64Bytes), toHexUpper(digest))
}

// 模拟 Python f"{v:.0f}"（正数域：≥2^53 的 double 必为整数；否则 +0.5 截断）
func intStringF0(v: Float64): String {
    if (v >= 9007199254740992.0) {
        return "${Int64(v)}"
    }
    return "${Int64(v + 0.5)}"
}

// 由（已含时钟偏移校正的）Unix 时间戳生成 v2 Sec-MS-GEC token
public func secMsGecFromTimestamp(ticksUnix: Float64): String {
    var ticks = ticksUnix + WIN_EPOCH_F
    // ticks -= ticks % 300（Python 语义的正模）
    let r = fmod(ticks, 300.0)
    ticks -= if (r < 0.0) { r + 300.0 } else { r }
    ticks *= 10000000.0
    let strToHash = intStringF0(ticks) + DRM_TRUSTED_CLIENT_TOKEN
    let (cs64, sha256) = tokenHash(strToHash.toArray())
    return cs64 + "-" + sha256
}

// ============================ 时钟偏移管理（M2 / T2.5） ============================

/*
 * DRM 自动校时（对齐计划 T2.5：取服务端 Date 头计算偏移，替换本地时钟）。
 *  - parseHttpDate：解析 RFC 7231 IMF-fixdate（"Tue, 28 Nov 2026 06:00:00 GMT"）
 *  - DrmClockSkew：偏移保持（线程安全）；nowUnixMs() = 本地 + 偏移
 *  - 验收：偏移 ±5s 场景生成的令牌仍有效（secMsGecFromTimestamp 输入校正后的时间戳）
 */
public class DrmClockSkew {
    // 月份表（IMF-fixdate 用缩写）
    static let MONTH_DAYS = [31, 28, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31]
    static let MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    private var skewMs: Int64 = 0
    private var synced = false
    private let mtx = ReentrantMutex()

    public init() {}

    // 解析 "Tue, 28 Nov 2026 06:00:00 GMT" → Unix 秒（失败返回 None）
    public static func parseHttpDate(header: String): Option<Int64> {
        // 取逗号后部分
        let parts = header.split(",")
        let rest = if (parts.size >= 2) { parts[1].trimAscii() } else { header }
        // "28 Nov 2026 06:00:00 GMT"
        let fields = rest.split(" ")
        if (fields.size < 4) {
            return None
        }
        let dayS = fields[0]
        let monS = fields[1]
        let yearS = fields[2]
        let timeS = fields[3]
        var day = 0
        var year = 0
        try {
            day = Int64.parse(dayS)
            year = Int64.parse(yearS)
        } catch (_: Exception) {
            return None
        }
        var mon = -1
        for (i in 0..MONTHS.size) {
            if (MONTHS[i] == monS) {
                mon = i + 1
                break
            }
        }
        if (mon < 1) {
            return None
        }
        let hms = timeS.split(":")
        if (hms.size != 3) {
            return None
        }
        var h = 0
        var m = 0
        var s = 0
        try {
            h = Int64.parse(hms[0])
            m = Int64.parse(hms[1])
            s = Int64.parse(hms[2])
        } catch (_: Exception) {
            return None
        }
        // 公历 → Unix 天数（1970-01-01 起；含闰年）
        var days = daysFromCivil(year, mon, day)
        let unixSec = days * 86400 + h * 3600 + m * 60 + s
        return Some(unixSec)
    }

    // days: 从 1970-01-01 起的天数（Howard Hinnant 算法）
    static func daysFromCivil(y: Int64, m: Int64, d: Int64): Int64 {
        var yy = y
        if (m <= 2) {
            yy -= 1
        }
        let era = floorDiv(yy, 400)
        let yoe = yy - era * 400
        let mp = (m + 9) % 12
        let doy = (153 * mp + 2) / 5 + d - 1
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy
        era * 146097 + doe - 719468
    }

    static func floorDiv(a: Int64, b: Int64): Int64 {
        let q = a / b
        if ((a % b != 0) && ((a < 0) != (b < 0))) {
            return q - 1
        }
        q
    }

    // 用服务端 Date 头同步偏移
    public func syncFromHeader(dateHeader: String): Bool {
        match (parseHttpDate(dateHeader)) {
            case Some(serverSec) =>
                let serverMs = serverSec * 1000
                let localMs = DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()
                synchronized(mtx) {
                    skewMs = serverMs - localMs
                    synced = true
                }
                true
            case None => false
        }
    }

    public func setSkewMs(ms: Int64): Unit {
        synchronized(mtx) {
            skewMs = ms
            synced = true
        }
    }

    // 校正后的当前 Unix 毫秒（本地 + 偏移）
    public func nowUnixMs(): Int64 {
        var s = 0
        synchronized(mtx) {
            s = skewMs
        }
        DateTime.nowUTC().toUnixTimeStamp().toMilliseconds() + s
    }

    public func currentSkewMs(): Int64 {
        synchronized(mtx) {
            skewMs
        }
    }

    public func isSynced(): Bool {
        synchronized(mtx) {
            synced
        }
    }
}
