package ppc_engines

/*
 * 字节工具：大/小端读取、十六进制、模 2^32 算术助手。
 *
 * 仓颉整数运算带溢出检查（UInt32 乘加越界即运行期异常），
 * 故所有「回绕算术」一律经 UInt64 中转再截断 —— 与 Python
 * 任意精度 + 掩码的语义完全一致。
 */

// 模 2^32 加法
func ad(a: UInt32, b: UInt32): UInt32 {
    UInt32((UInt64(a) + UInt64(b)) & 0xFFFFFFFFu64)
}

// 模 2^32 乘法
func mu(a: UInt32, b: UInt32): UInt32 {
    UInt32((UInt64(a) * UInt64(b)) & 0xFFFFFFFFu64)
}

// 32 位循环右移
func rotr32(x: UInt32, n: UInt32): UInt32 {
    (x >> n) | (x << (32u32 - n))
}

// 32 位循环左移 16
func rol16(v: UInt32): UInt32 {
    (v << 16) | (v >> 16)
}

// 大端读 UInt32
func beU32(d: Array<UInt8>, off: Int64): UInt32 {
    (UInt32(d[off]) << 24) | (UInt32(d[off + 1]) << 16) | (UInt32(d[off + 2]) << 8) | UInt32(d[off + 3])
}

// 小端读 UInt32
func leU32(d: Array<UInt8>, off: Int64): UInt32 {
    (UInt32(d[off])) | (UInt32(d[off + 1]) << 8) | (UInt32(d[off + 2]) << 16) | (UInt32(d[off + 3]) << 24)
}

// 大端读 UInt64
func beU64(d: Array<UInt8>, off: Int64): UInt64 {
    (UInt64(beU32(d, off)) << 32) | UInt64(beU32(d, off + 4))
}

// 大端写 UInt32
func putBe32(v: UInt32): Array<UInt8> {
    [UInt8((v >> 24) & 0xFFu32), UInt8((v >> 16) & 0xFFu32), UInt8((v >> 8) & 0xFFu32), UInt8(v & 0xFFu32)]
}

// 小端写 UInt32
func putLe32(v: UInt32): Array<UInt8> {
    [UInt8(v & 0xFFu32), UInt8((v >> 8) & 0xFFu32), UInt8((v >> 16) & 0xFFu32), UInt8((v >> 24) & 0xFFu32)]
}

// 大端写 UInt64
func putBe64(v: UInt64): Array<UInt8> {
    let hi = putBe32(UInt32(v >> 32))
    let lo = putBe32(UInt32(v & 0xFFFFFFFFu64))
    return hi.concat(lo)
}

// 字节数组 → 大写十六进制串
func toHexUpper(d: Array<UInt8>): String {
    const DIGITS = "0123456789ABCDEF"
    let out = Array<UInt8>(d.size * 2, repeat: 0u8)
    for (i in 0..d.size) {
        out[i * 2] = DIGITS[Int64((d[i] >> 4) & 0xFu8)]
        out[i * 2 + 1] = DIGITS[Int64(d[i] & 0xFu8)]
    }
    return String.fromUtf8(out)
}

// 取字节切片
func byteSlice(d: Array<UInt8>, start: Int64, end: Int64): Array<UInt8> {
    let out = Array<UInt8>(end - start, repeat: 0u8)
    var i = start
    while (i < end) {
        out[i - start] = d[i]
        i += 1
    }
    return out
}

// 字节数组拼接
func concatBytes(a: Array<UInt8>, b: Array<UInt8>): Array<UInt8> {
    let out = Array<UInt8>(a.size + b.size, repeat: 0u8)
    var i = 0
    while (i < a.size) {
        out[i] = a[i]
        i += 1
    }
    var j = 0
    while (j < b.size) {
        out[a.size + j] = b[j]
        j += 1
    }
    return out
}
