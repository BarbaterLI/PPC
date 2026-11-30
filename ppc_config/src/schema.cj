package ppc_config
import ppc_yaml.YamlValue
import std.collection.ArrayList

/*
 * 配置 schema 域：默认值构造（对齐 Python src/config/schemas 全部子模块）。
 * 以 YamlValue（保序映射）为核心；强类型访问走 accessor.cj 的点路径读取。
 */

public const PPC_CONFIG_VERSION = "12.0.1"

// ---------------------------------------------------------------------------
// 段默认值
// ---------------------------------------------------------------------------

func m(pairs: Array<(String, YamlValue)>): YamlValue {
    let l = ArrayList<(String, YamlValue)>([])
    for (p in pairs) {
        l.add(p)
    }
    return YamlValue.YMap(l)
}

func s(v: String): YamlValue { return YamlValue.YStr(v) }
func i(v: Int64): YamlValue { return YamlValue.YInt(v) }
func f(v: Float64): YamlValue { return YamlValue.YFloat(v) }
func b(v: Bool): YamlValue { return YamlValue.YBool(v) }
func ls(items: Array<String>): YamlValue {
    let l = ArrayList<YamlValue>([])
    for (x in items) {
        l.add(YamlValue.YStr(x))
    }
    return YamlValue.YSeq(l)
}

public let DEFAULT_PUNCTUATIONS: Array<String> =
    ["。", "！", "？", "；", "，", "、", "……", "——", ".", "!", "?", ";", ",", "\n"]

let DEFAULT_USER_AGENTS: Array<String> = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36 Edg/142.0.0.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36 Edg/141.0.0.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0",
]

public func defaultCore(): YamlValue {
    return m([
        ("log_level", s("info")),
        ("progress_interval", i(10)),
    ])
}

public func defaultTextNormalization(): YamlValue {
    return m([
        ("enable_text_normalization", b(true)),
        ("enable_whitespace_normalization", b(true)),
        ("enable_linebreak_normalization", b(true)),
        ("enable_punctuation_normalization", b(true)),
        ("enable_trim_whitespace", b(true)),
        ("enable_empty_line_normalization", b(true)),
        ("max_consecutive_empty_lines", i(2)),
    ])
}

func defaultMergeCut(): YamlValue {
    return m([
        ("enabled", b(false)),
        ("max_merge_chars", i(1300)),
        ("max_merge_bytes", i(4000)),
        ("cleanup_segment_cache", b(true)),
        ("max_merge_pieces", i(64)),
        ("only_short_segments", b(true)),
        ("merge_scope", s("pool")),
        ("fallback_to_per_piece", b(true)),
        ("subtitle_output", b(false)),
        ("subtitle_dir", s("")),
    ])
}

func defaultLlmAssign(): YamlValue {
    return m([
        ("enabled", b(false)),
        ("base_url", s("https://api.openai.com/v1")),
        ("api_key", s("")),
        ("model", s("gpt-4o-mini")),
        ("temperature", f(0.0)),
        ("chunk_chars", i(6000)),
        ("max_input_tokens", i(0)),
        ("timeout", f(120.0)),
        ("persist_cast", s("")),
        ("candidate_voices", ls(Array<String>())),
        ("main_roles", m(Array<(String, YamlValue)>())),
        ("narrator", s("")),
        ("default", s("")),
    ])
}

func defaultAnnotate(): YamlValue {
    return m([
        ("enabled", b(false)),
        ("base_url", s("https://api.openai.com/v1")),
        ("api_key", s("")),
        ("model", s("gpt-4o-mini")),
        ("temperature", f(0.0)),
        ("max_output_tokens", i(16384)),
        ("max_input_chars", i(80000)),
        ("max_input_tokens", i(0)),
        ("max_output_chars", i(60000)),
        ("max_calls", i(0)),
        ("timeout", f(900.0)),
        ("cache_dir", s("")),
        ("marker_policy", s("all")),
    ])
}

func defaultStripAttribution(): YamlValue {
    return m([
        ("enabled", b(false)),
        ("mode", s("pure")),
    ])
}

func defaultAntiRisk(): YamlValue {
    return m([
        ("enabled", b(true)),
        ("backend", s("auto")),
        ("user_agents", ls(DEFAULT_USER_AGENTS)),
        ("muid_persist", b(true)),
        ("muid_file", s("~/.cache/ppc/edge_muid")),
        ("muid_rotate_hours", f(24.0)),
        ("jitter_enabled", b(true)),
        ("jitter_max_seconds", f(2.0)),
        ("proxy", s("")),
        ("voice_fallbacks", ls(Array<String>())),
        ("max_connect_retries", i(2)),
        ("request_timeout_seconds", f(30.0)),
        ("ua_health_cooldown_seconds", f(300.0)),
        ("ua_no_audio_threshold", i(3)),
        ("ua_switch_on_no_audio", b(true)),
        ("ua_switch_max_attempts", i(2)),
    ])
}

public func defaultTts(): YamlValue {
    return m([
        ("preset", s("balanced")),
        ("voice", s("zh-CN-XiaoxiaoNeural")),
        ("backend_plugin", s("")),
        ("cast_file", s("")),
        ("concurrency", i(8)),
        ("retries", i(3)),
        ("timeout", i(120)),
        ("timeout_mode", s("auto")),
        ("timeout_min", i(50)),
        ("timeout_max", i(720)),
        ("max_segment_length", i(2500)),
        ("min_segment_length", i(100)),
        ("enable_segmentation", b(true)),
        ("text_normalization", defaultTextNormalization()),
        ("punctuations", ls(DEFAULT_PUNCTUATIONS)),
        ("segment_silence_ms", i(100)),
        ("segment_bitrate", s("48k")),
        ("buffer_size", i(32)),
        ("rate_limit", i(100)),
        ("rate", s("+0%")),
        ("pitch", s("+0Hz")),
        ("ema_alpha", f(0.3)),
        ("quarantine_delay", f(300.0)),
        ("timeout_history_size", i(100)),
        ("timeout_multiplier", f(1.0)),
        ("timeout_p95_weight", f(0.6)),
        ("timeout_avg_weight", f(0.4)),
        ("timeout_safety_margin", f(1.2)),
        ("timeout_history_min_samples", i(10)),
        ("timeout_text_factor", f(0.01)),
        ("timeout_audio_factor", f(0.5)),
        ("timeout_max_history", f(300.0)),
        ("timeout_length_bonus_per_1000", f(10.0)),
        ("timeout_heuristic_grow_factor", f(1.25)),
        ("timeout_heuristic_shrink_ratio", f(0.8)),
        ("api_concurrency", YamlValue.YNull),
        ("ramp_up_enabled", b(false)),
        ("ramp_up_duration", f(30.0)),
        ("anti_risk_control", defaultAntiRisk()),
        ("merge_cut", defaultMergeCut()),
        ("llm_assign", defaultLlmAssign()),
        ("annotate", defaultAnnotate()),
        ("strip_attribution", defaultStripAttribution()),
    ])
}

public func defaultSplit(): YamlValue {
    return m([
        ("preset", s("chinese_novel")),
        ("min_chapter_length", i(100)),
        ("encoding_fallback", ls(["utf-8", "gb18030", "gbk", "gb2312", "utf-16", "utf-16-le", "utf-16-be"])),
        ("encoding_detect_buffer", i(1024)),
        ("max_filename_length", i(100)),
        ("custom_rules", YamlValue.YSeq(ArrayList<YamlValue>())),
        ("add_title_separator", b(true)),
        ("hierarchical_split", b(false)),
        ("volume_dir_prefix", s("{volume}")),
        ("chapter_file_prefix", s("{index:03d}")),
    ])
}

public func defaultBatch(): YamlValue {
    return m([
        ("max_size_mb", i(95)),
        ("max_files_per_batch", i(500)),
    ])
}

public func defaultPerformance(): YamlValue {
    return m([
        ("max_file_cache_size", i(100)),
        ("stream_flush_threshold", i(10)),
    ])
}

public func defaultNetwork(): YamlValue {
    return m([
        ("timeout", i(5)),
    ])
}

public func defaultReliability(): YamlValue {
    return m([
        ("tts_retry", m([
            ("max_retries", i(3)),
            ("base_delay", f(1.0)),
            ("max_delay", f(60.0)),
            ("exponential_base", f(2.0)),
            ("jitter", f(0.1)),
        ])),
        ("network_retry", m([
            ("max_retries", i(5)),
            ("base_delay", f(0.5)),
            ("max_delay", f(30.0)),
            ("exponential_base", f(2.0)),
            ("jitter", f(0.1)),
        ])),
        ("tts_circuit", m([
            ("failure_threshold", i(5)),
            ("success_threshold", i(3)),
            ("timeout_seconds", f(60.0)),
            ("half_open_max_calls", i(3)),
            ("window_seconds", f(60.0)),
            ("trip_strategy", s("combined")),
            ("minimum_calls", i(10)),
            ("failure_rate_threshold", f(0.5)),
            ("slow_call_duration_threshold", f(30.0)),
            ("slow_call_rate_threshold", f(0.8)),
            ("consecutive_failure_threshold", i(5)),
            ("half_open_canary_ratio", f(0.05)),
        ])),
        ("tts_no_audio", m([
            ("enabled", b(true)),
            ("max_retries", i(5)),
            ("delay_seconds", f(5.0)),
            ("count_in_total_retries", b(false)),
        ])),
    ])
}

public func defaultDistributed(): YamlValue {
    return m([
        ("node_max_concurrency", i(4)),
        ("nodes", YamlValue.YSeq(ArrayList<YamlValue>())),
    ])
}

public func defaultExtensions(): YamlValue {
    return m([
        ("enabled", b(true)),
        ("extension_dirs", ls(["extensions"])),
        ("auto_load", b(true)),
    ])
}

public func defaultFanqie(): YamlValue {
    return m([
        ("use_mirror", b(true)),
        ("mirror", s("gh.llkk.cc")),
        ("prefer_musl", b(false)),
        ("server_host", s("127.0.0.1")),
        ("server_port", i(18423)),
    ])
}

public func defaultOutput(): YamlValue {
    return m([
        ("default_format", s("mp3")),
        ("metadata_embed", b(true)),
        ("silence_between_chapters_ms", i(500)),
    ])
}

/// 完整默认配置（= Python 预设 balanced 基线 = _v6_defaults）
public func defaultConfig(): YamlValue {
    return m([
        ("version", s(PPC_CONFIG_VERSION)),
        ("core", defaultCore()),
        ("tts", defaultTts()),
        ("split", defaultSplit()),
        ("batch", defaultBatch()),
        ("performance", defaultPerformance()),
        ("network", defaultNetwork()),
        ("reliability", defaultReliability()),
        ("distributed", defaultDistributed()),
        ("extensions", defaultExtensions()),
        ("fanqie", defaultFanqie()),
        ("output", defaultOutput()),
    ])
}
