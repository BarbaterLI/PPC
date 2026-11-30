package ppc_text

import std.convert.Parsable

/*
 * 角色级音调/语速/音量的解析与合成（M3 / T3.2）。
 *
 * 对齐 Python: src/text/cast_prosody.py。
 *  - cast 角色配的是相对全局的偏移，最终值 = 全局 + 偏移
 *  - 夹取：rate/volume ∈ [-100%, +100%]，pitch ∈ [-100Hz, +100Hz]
 */

public const RATE_LIMIT: Int64 = 100
public const VOLUME_LIMIT: Int64 = 100
public const PITCH_LIMIT: Int64 = 100

// 解析 "+15%" / "-10Hz" 为带符号整数（省略符号按正数）
func parseSignedValue(raw: String, unit: String, label: String): Int64 {
    let text = trimSpaces(raw)
    // ^([+-]?)(\d+)unit$，unit 为 "%" 或 "Hz"
    var idx = 0
    let rs = text.toRuneArray()
    if (idx < rs.size && (rs[idx] == r'+' || rs[idx] == r'-')) {
        idx += 1
    }
    let sign = if (idx > 0 && rs[0] == r'-') { -1 } else { 1 }
    var numStr = StringBuilder()
    while (idx < rs.size && isAsciiDigitRune(rs[idx])) {
        numStr.append(rs[idx])
        idx += 1
    }
    // 消费 unit 后缀（全部字符逐一匹配）
    let unitRs = unit.toRuneArray()
    var unitOk = true
    for (u in unitRs) {
        if (idx >= rs.size || rs[idx] != u) {
            unitOk = false
            break
        }
        idx += 1
    }
    if (numStr.toString().size == 0 || !unitOk || idx != rs.size) {
        throw IllegalArgumentException("格式无效: '${raw}'，应形如 '+15${unit}' / '-10${unit}'（${label}）")
    }
    sign * Int64.parse(numStr.toString())
}

func formatSigned(value: Int64, unit: String): String {
    if (value >= 0) {
        "+${value}${unit}"
    } else {
        "${value}${unit}"
    }
}

func clampValue(value: Int64, limit: Int64): Int64 {
    if (value > limit) {
        limit
    } else if (value < -limit) {
        -limit
    } else {
        value
    }
}

// ================================ 归一化 ================================

// "+15%"/"15%"/-10Hz → 规范带符号串
public func normalizeRate(raw: String): String {
    formatSigned(parseSignedValue(raw, "%", "rate"), "%")
}

public func normalizePitch(raw: String): String {
    formatSigned(parseSignedValue(raw, "Hz", "pitch"), "Hz")
}

public func normalizeVolume(raw: String): String {
    formatSigned(parseSignedValue(raw, "%", "volume"), "%")
}

// ================================ 合成（全局 + 偏移） ================================

public func composeRate(globalValue: String, offset!: String = "+0%"): String {
    let g = parseSignedValue(globalValue, "%", "rate")
    let o = parseSignedValue(offset, "%", "rate offset")
    formatSigned(clampValue(g + o, RATE_LIMIT), "%")
}

public func composeVolume(globalValue: String, offset!: String = "+0%"): String {
    let g = parseSignedValue(globalValue, "%", "volume")
    let o = parseSignedValue(offset, "%", "volume offset")
    formatSigned(clampValue(g + o, VOLUME_LIMIT), "%")
}

public func composePitch(globalValue: String, offset!: String = "+0Hz"): String {
    let g = parseSignedValue(globalValue, "Hz", "pitch")
    let o = parseSignedValue(offset, "Hz", "pitch offset")
    formatSigned(clampValue(g + o, PITCH_LIMIT), "Hz")
}
