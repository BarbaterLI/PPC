package ppc_config
import ppc_yaml.{YamlValue, mapGet}
import std.collection.ArrayList

/*
 * 配置校验（对齐 Pydantic 的 ge/le/枚举/交叉字段校验）。
 * 校验以「宽松」为原则：类型/范围错误返回错误列表，不抛异常（与 Python
 * 加载失败回退默认的行为一致）；调用方决定是否拒绝。
 */

/// 在 cfg 中按点路径取子映射
func section(v: YamlValue, key: String): YamlValue {
    match (mapGet(v, key)) {
        case Some(sub) => return sub
        case None => return YamlValue.YMap(ArrayList<(String, YamlValue)>())
    }
}

func getInt(v: YamlValue, key: String, dft: Int64): Int64 {
    match (mapGet(v, key)) {
        case Some(YamlValue.YInt(n)) => return n
        case Some(YamlValue.YFloat(x)) => return Int64(x)
        case _ => return dft
    }
}

func getFloat(v: YamlValue, key: String, dft: Float64): Float64 {
    match (mapGet(v, key)) {
        case Some(YamlValue.YFloat(x)) => return x
        case Some(YamlValue.YInt(n)) => return Float64(n)
        case _ => return dft
    }
}

func getStr(v: YamlValue, key: String, dft: String): String {
    match (mapGet(v, key)) {
        case Some(YamlValue.YStr(x)) => return x
        case _ => return dft
    }
}

/// 校验 int 字段范围，违规加入 errors
func checkInt(errors: ArrayList<String>, v: YamlValue, sectionName: String, key: String,
        ge: Int64, le: Int64): Unit {
    match (mapGet(v, key)) {
        case Some(YamlValue.YInt(n)) =>
            if (n < ge || n > le) {
                errors.add("${sectionName}.${key}=${n} 不在 [${ge}, ${le}] 范围内")
            }
        case Some(YamlValue.YFloat(_)) => ()
        case Some(_) => errors.add("${sectionName}.${key} 应为整数")
        case None => ()
    }
}

func checkFloat(errors: ArrayList<String>, v: YamlValue, sectionName: String, key: String,
        ge: Float64, le: Float64): Unit {
    match (mapGet(v, key)) {
        case Some(YamlValue.YFloat(x)) =>
            if (x < ge || x > le) {
                errors.add("${sectionName}.${key}=${x} 不在 [${ge}, ${le}] 范围内")
            }
        case Some(YamlValue.YInt(n)) =>
            let x = Float64(n)
            if (x < ge || x > le) {
                errors.add("${sectionName}.${key}=${x} 不在 [${ge}, ${le}] 范围内")
            }
        case Some(_) => errors.add("${sectionName}.${key} 应为数值")
        case None => ()
    }
}

func checkEnum(errors: ArrayList<String>, v: YamlValue, sectionName: String, key: String,
        allowed: Array<String>): Unit {
    match (mapGet(v, key)) {
        case Some(YamlValue.YStr(x)) =>
            var ok = false
            for (a in allowed) {
                if (a == x) {
                    ok = true
                    break
                }
            }
            if (!ok) {
                errors.add("${sectionName}.${key}='${x}' 必须是 ${joinStr(allowed)} 之一")
            }
        case _ => ()
    }
}

func joinStr(items: Array<String>): String {
    var sb = StringBuilder()
    for (i in 0..items.size) {
        if (i > 0) {
            sb.append(" | ")
        }
        sb.append(items[i])
    }
    return sb.toString()
}

/// "+40%" / "-10%" / "40%"（无符号 → 补 +）格式校验
func isValidRateFormat(v: String): Bool {
    if (v.isEmpty()) {
        return false
    }
    var start = 0
    if (v[0] == 0x2Bu8 || v[0] == 0x2Du8) { // + / -
        start = 1
    }
    // 至少 1 位数字 + '%'（ASCII 域内字节判定即可）
    let digitsEnd = v.size - 1
    if (digitsEnd <= start) {
        return false
    }
    if (v[digitsEnd] != 0x25u8) { // %
        return false
    }
    for (i in start..digitsEnd) {
        if (v[i] < 0x30u8 || v[i] > 0x39u8) {
            return false
        }
    }
    return true
}

/// "+20Hz"（大小写不敏感）格式校验
func isValidPitchFormat(v: String): Bool {
    if (v.size < 3) {
        return false
    }
    var start = 0
    if (v[0] == 0x2Bu8 || v[0] == 0x2Du8) {
        start = 1
    }
    let digitsEnd = v.size - 2
    if (digitsEnd <= start - 1 || digitsEnd < start) {
        return false
    }
    if (digitsEnd - start < 1) {
        return false
    }
    for (i in start..digitsEnd) {
        if (v[i] < 0x30u8 || v[i] > 0x39u8) {
            return false
        }
    }
    return v.endsWith("Hz") || v.endsWith("hz") || v.endsWith("HZ")
}

/// 规整 rate：无符号 "40%" → "+40%"（对齐 Python model_validator）
public func normalizeRate(v: String): String {
    var t = v
    while (t.size > 0 && (t[0] == 0x20u8 || t[0] == 0x09u8)) {
        t = t[1..t.size]
    }
    if (t.size > 0 && t[0] != 0x2Bu8 && t[0] != 0x2Du8) {
        return "+${t}"
    }
    return t
}

/// 规整 pitch：无符号 "20Hz" → "+20Hz"
public func normalizePitch(v: String): String {
    var t = v
    while (t.size > 0 && (t[0] == 0x20u8 || t[0] == 0x09u8)) {
        t = t[1..t.size]
    }
    if (t.size > 0 && t[0] != 0x2Bu8 && t[0] != 0x2Du8) {
        return "+${t}"
    }
    return t
}

/// 完整配置校验：返回错误列表（空列表 = 通过）
public func validateConfig(cfg: YamlValue): ArrayList<String> {
    let errors = ArrayList<String>([])

    // core
    let core = section(cfg, "core")
    checkEnum(errors, core, "core", "log_level", ["debug", "info", "warning", "error"])
    checkInt(errors, core, "core", "progress_interval", 1, 100)

    // tts
    let tts = section(cfg, "tts")
    checkInt(errors, tts, "tts", "concurrency", 1, 64)
    checkInt(errors, tts, "tts", "retries", 0, 10)
    checkInt(errors, tts, "tts", "timeout_min", 10, 450)
    checkInt(errors, tts, "tts", "timeout_max", 60, 3600)
    checkInt(errors, tts, "tts", "max_segment_length", 100, 99999999)
    checkInt(errors, tts, "tts", "min_segment_length", 10, 1000)
    checkInt(errors, tts, "tts", "segment_silence_ms", 0, 1000)
    checkInt(errors, tts, "tts", "timeout_history_size", 10, 1000)
    checkEnum(errors, tts, "tts", "timeout_mode", ["fixed", "auto", "adaptive", "synthetic"])
    checkFloat(errors, tts, "tts", "ema_alpha", 0.0, 1.0)
    checkFloat(errors, tts, "tts", "quarantine_delay", 0.0, 3600.0)
    checkFloat(errors, tts, "tts", "timeout_multiplier", 0.1, 5.0)
    // rate / pitch 格式（对齐 cross-fields 校验）
    let rateRaw = getStr(tts, "rate", "+0%")
    if (!isValidRateFormat(rateRaw)) {
        errors.add("tts.rate='${rateRaw}' 格式无效，应为 '+0%'、'+40%'、'-10%' 等")
    }
    let pitchRaw = getStr(tts, "pitch", "+0Hz")
    if (!isValidPitchFormat(pitchRaw)) {
        errors.add("tts.pitch='${pitchRaw}' 格式无效，应为 '+0Hz'、'+20Hz'、'-30Hz' 等")
    }
    let timeoutMin = getInt(tts, "timeout_min", 50)
    let timeoutMax = getInt(tts, "timeout_max", 720)
    if (timeoutMin > timeoutMax) {
        errors.add("tts.timeout_min (${timeoutMin}) 不能大于 timeout_max (${timeoutMax})")
    }
    let minSeg = getInt(tts, "min_segment_length", 100)
    let maxSeg = getInt(tts, "max_segment_length", 2500)
    if (minSeg > maxSeg) {
        errors.add("tts.min_segment_length (${minSeg}) 不能大于 max_segment_length (${maxSeg})")
    }
    let timeoutV = getInt(tts, "timeout", 120)
    if (timeoutV > 0 && !(timeoutMin <= timeoutV && timeoutV <= timeoutMax)) {
        errors.add("tts.timeout (${timeoutV}) 不在 [${timeoutMin}, ${timeoutMax}] 范围内")
    }

    // tts.anti_risk_control
    let arc = section(tts, "anti_risk_control")
    checkEnum(errors, arc, "tts.anti_risk_control", "backend", ["auto", "builtin", "env"])
    checkInt(errors, arc, "tts.anti_risk_control", "max_connect_retries", 0, 10)
    checkFloat(errors, arc, "tts.anti_risk_control", "request_timeout_seconds", 1.0, 300.0)
    checkFloat(errors, arc, "tts.anti_risk_control", "muid_rotate_hours", 1.0, 168.0)
    checkFloat(errors, arc, "tts.anti_risk_control", "jitter_max_seconds", 0.0, 10.0)

    // tts.text_normalization
    let tn = section(tts, "text_normalization")
    checkInt(errors, tn, "tts.text_normalization", "max_consecutive_empty_lines", 1, 10)

    // tts.merge_cut
    let mc = section(tts, "merge_cut")
    checkInt(errors, mc, "tts.merge_cut", "max_merge_chars", 100, 100000)
    checkInt(errors, mc, "tts.merge_cut", "max_merge_bytes", 256, 200000)
    checkInt(errors, mc, "tts.merge_cut", "max_merge_pieces", 2, 512)
    checkEnum(errors, mc, "tts.merge_cut", "merge_scope", ["pool", "adjacent"])

    // tts.llm_assign / annotate
    let la = section(tts, "llm_assign")
    checkFloat(errors, la, "tts.llm_assign", "temperature", 0.0, 2.0)
    checkInt(errors, la, "tts.llm_assign", "chunk_chars", 500, 100000)
    checkFloat(errors, la, "tts.llm_assign", "timeout", 5.0, 600.0)
    let an = section(tts, "annotate")
    checkFloat(errors, an, "tts.annotate", "temperature", 0.0, 2.0)
    checkInt(errors, an, "tts.annotate", "max_output_tokens", 1024, 384000)
    checkFloat(errors, an, "tts.annotate", "timeout", 5.0, 1800.0)
    checkEnum(errors, an, "tts.annotate", "marker_policy", ["all", "changes"])
    let sa = section(tts, "strip_attribution")
    checkEnum(errors, sa, "tts.strip_attribution", "mode", ["pure", "verb"])

    // split
    let split = section(cfg, "split")
    checkInt(errors, split, "split", "min_chapter_length", 10, 99999999)
    checkInt(errors, split, "split", "encoding_detect_buffer", 256, 8192)
    checkInt(errors, split, "split", "max_filename_length", 50, 200)

    // batch / performance / network
    let batch = section(cfg, "batch")
    checkInt(errors, batch, "batch", "max_size_mb", 1, 99999999)
    checkInt(errors, batch, "batch", "max_files_per_batch", 1, 99999999)
    let perf = section(cfg, "performance")
    checkInt(errors, perf, "performance", "stream_flush_threshold", 1, 99999999)
    let net = section(cfg, "network")

    // reliability
    let rel = section(cfg, "reliability")
    let ttsRetry = section(rel, "tts_retry")
    checkInt(errors, ttsRetry, "reliability.tts_retry", "max_retries", 0, 20)
    checkFloat(errors, ttsRetry, "reliability.tts_retry", "base_delay", 0.1, 60.0)
    checkFloat(errors, ttsRetry, "reliability.tts_retry", "max_delay", 1.0, 300.0)
    checkFloat(errors, ttsRetry, "reliability.tts_retry", "exponential_base", 1.1, 5.0)
    checkFloat(errors, ttsRetry, "reliability.tts_retry", "jitter", 0.0, 0.5)
    let retryBase = getFloat(ttsRetry, "base_delay", 1.0)
    let retryMax = getFloat(ttsRetry, "max_delay", 60.0)
    if (retryBase > retryMax) {
        errors.add("reliability.tts_retry.base_delay (${retryBase}) 不能大于 max_delay (${retryMax})")
    }
    let netRetry = section(rel, "network_retry")
    checkInt(errors, netRetry, "reliability.network_retry", "max_retries", 0, 20)
    let cb = section(rel, "tts_circuit")
    checkInt(errors, cb, "reliability.tts_circuit", "failure_threshold", 1, 20)
    checkInt(errors, cb, "reliability.tts_circuit", "success_threshold", 1, 10)
    checkFloat(errors, cb, "reliability.tts_circuit", "timeout_seconds", 10.0, 300.0)
    checkFloat(errors, cb, "reliability.tts_circuit", "window_seconds", 10.0, 300.0)
    checkEnum(errors, cb, "reliability.tts_circuit", "trip_strategy",
        ["error_rate", "slow_call_rate", "consecutive_failures", "combined"])
    checkFloat(errors, cb, "reliability.tts_circuit", "half_open_canary_ratio", 0.000001, 1.0)
    let noAudio = section(rel, "tts_no_audio")
    checkInt(errors, noAudio, "reliability.tts_no_audio", "max_retries", 0, 50)
    checkFloat(errors, noAudio, "reliability.tts_no_audio", "delay_seconds", 0.0, 60.0)

    // distributed
    let dist = section(cfg, "distributed")
    checkInt(errors, dist, "distributed", "node_max_concurrency", 1, 64)

    // fanqie
    let fq = section(cfg, "fanqie")
    checkInt(errors, fq, "fanqie", "server_port", 1, 65535)

    // output
    let out = section(cfg, "output")
    checkEnum(errors, out, "output", "default_format", ["mp3", "wav", "ogg", "aac"])
    checkInt(errors, out, "output", "silence_between_chapters_ms", 0, 5000)

    return errors
}
