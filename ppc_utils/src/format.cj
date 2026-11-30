package ppc_utils

/*
 * 格式化 helper —— 对齐 Python src/utils/format.py
 * - format_duration: <60s → "45.3s"; <3600s → "23m 45s"; >=3600s → "1h 23m"
 * - format_bytes: 1024 进制，"1.23 MB"，整数 B 保持整数
 * - truncate: 超长截断加 "…"
 */

public func formatDuration(seconds: Float64): String {
    if (seconds < 60.0) {
        return "${formatFloat1(seconds)}s"
    }
    if (seconds < 3600.0) {
        let m = Int64(seconds / 60.0)
        let s = Int64(seconds) % 60
        return "${m}m ${s}s"
    }
    let h = Int64(seconds / 3600.0)
    let m = (Int64(seconds) % 3600) / 60
    return "${h}h ${m}m"
}

/// 保留 1 位小数（四舍五入，去掉无意义的 .0 尾零 —— Python f"{x:.1f}" 保留 .0，这里保持一致输出 "45.0s" 风格）
func formatFloat1(v: Float64): String {
    // 等价 Python f"{v:.1f}"：round-half-even 与 sprintf 一致即可
    let s = sprintf1(v)
    return s
}

/// 用 toString 全精度会带科学计数/长尾，手工实现 %.1f
func sprintf1(v: Float64): String {
    let neg = v < 0.0
    let a = if (neg) { -v } else { v }
    var scaled = a * 10.0 + 0.5
    // 防 1.15*10=11.499999... 类浮点误差：贴近整数的微调
    let r = scaled - Float64(Int64(scaled))
    if (r > 0.999) {
        scaled += 0.01
    }
    var ipart = Int64(scaled) / 10
    var fpart = Int64(scaled) % 10
    // fpart==10 时进位（如 0.96*10+0.5=10.1）
    if (fpart >= 10) {
        fpart -= 10
        ipart += 1
    }
    let sign = if (neg && (ipart > 0 || fpart > 0)) { "-" } else { "" }
    return "${sign}${ipart}.${fpart}"
}

public func formatBytes(n: Float64): String {
    let units = ["B", "KB", "MB", "GB", "TB", "PB"]
    var v = n
    var i = 0
    while (v >= 1024.0 && i < units.size - 1) {
        v /= 1024.0
        i += 1
    }
    if (i == 0) {
        return "${Int64(v)} ${units[i]}"
    }
    // %.2f：借 formatFloat 思路，两位小数
    return "${formatFloatN(v, 2)} ${units[i]}"
}

func formatFloatN(v: Float64, digits: Int64): String {
    var scale = 1.0
    for (_ in 0..digits) {
        scale *= 10.0
    }
    var scaled = v * scale + 0.5
    let r = scaled - Float64(Int64(scaled))
    if (r > 0.999) {
        scaled += 0.01
    }
    var ipart = Int64(scaled) / Int64(scale)
    var fpart = Int64(scaled) % Int64(scale)
    if (fpart >= Int64(scale)) {
        fpart -= Int64(scale)
        ipart += 1
    }
    // 补前导零（如 .5 → 0.50 / 1.05）
    var fs = fpart.toString()
    while (fs.size < digits) {
        fs = "0${fs}"
    }
    return "${ipart}.${fs}"
}

public func truncate(text: String, maxLen!: Int64 = 80): String {
    if (maxLen <= 1) {
        return text
    }
    // 仓颉 String.size 为 UTF-8 字节数；Python len() 为字符数 → 按 rune 计数对齐
    let runes = text.toRuneArray()
    if (Int64(runes.size) <= maxLen) {
        return text
    }
    var sb = StringBuilder()
    for (i in 0..maxLen - 1) {
        sb.append(runes[i])
    }
    return sb.toString() + "…"
}
