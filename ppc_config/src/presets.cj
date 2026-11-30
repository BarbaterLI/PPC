package ppc_config
import ppc_utils.deepMerge
import ppc_yaml.YamlValue
import std.collection.ArrayList

/*
 * 配置预设（对齐 Python src/config/presets.py）
 * speed / balanced / quality：基线默认 + 段覆盖。
 */

public func getPresetNames(): Array<String> {
    return ["speed", "balanced", "quality"]
}

/// 预设覆盖补丁（与 Python 各 PresetBuilder.overrides 一致）
func presetOverrides(name: String): YamlValue {
    if (name == "speed") {
        return m([
            ("core", m([
                ("log_level", s("warning")),
                ("progress_interval", i(20)),
            ])),
            ("tts", m([
                ("preset", s("speed")),
                ("voice", s("zh-CN-YunxiNeural")),
                ("concurrency", i(16)),
                ("retries", i(2)),
                ("timeout", i(90)),
                ("timeout_min", i(40)),
                ("timeout_max", i(450)),
                ("segment_silence_ms", i(50)),
                ("rate_limit", i(150)),
                ("ema_alpha", f(0.4)),
                ("anti_risk_control", m([
                    ("backend", s("auto")),
                    ("max_connect_retries", i(1)),
                    ("request_timeout_seconds", f(20.0)),
                    ("voice_fallbacks", ls(Array<String>())),
                ])),
            ])),
            ("split", m([("encoding_detect_buffer", i(512))])),
            ("performance", m([("stream_flush_threshold", i(20))])),
            ("network", m([("timeout", i(3))])),
            ("reliability", m([
                ("tts_retry", m([
                    ("max_retries", i(2)),
                    ("base_delay", f(1.0)),
                    ("max_delay", f(20.0)),
                ])),
                ("network_retry", m([
                    ("max_retries", i(3)),
                    ("base_delay", f(0.5)),
                    ("max_delay", f(15.0)),
                ])),
            ])),
        ])
    }
    if (name == "quality") {
        return m([
            ("core", m([("progress_interval", i(5))])),
            ("tts", m([
                ("preset", s("quality")),
                ("concurrency", i(4)),
                ("retries", i(5)),
                ("timeout", i(240)),
                ("timeout_mode", s("adaptive")),
                ("timeout_min", i(80)),
                ("timeout_max", i(1200)),
                ("max_segment_length", i(2000)),
                ("min_segment_length", i(150)),
                ("segment_silence_ms", i(150)),
                ("buffer_size", i(64)),
                ("rate_limit", i(50)),
                ("ema_alpha", f(0.2)),
                ("anti_risk_control", m([
                    ("backend", s("auto")),
                    ("max_connect_retries", i(3)),
                    ("request_timeout_seconds", f(60.0)),
                    ("voice_fallbacks", ls(["zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural"])),
                ])),
            ])),
            ("split", m([
                ("min_chapter_length", i(200)),
                ("encoding_detect_buffer", i(2048)),
            ])),
            ("batch", m([("max_files_per_batch", i(100))])),
            ("performance", m([
                ("max_file_cache_size", i(50)),
                ("stream_flush_threshold", i(5)),
            ])),
            ("network", m([("timeout", i(10))])),
            ("reliability", m([
                ("tts_retry", m([
                    ("max_retries", i(5)),
                    ("base_delay", f(1.0)),
                    ("max_delay", f(60.0)),
                    ("exponential_base", f(1.5)),
                    ("jitter", f(0.05)),
                ])),
                ("network_retry", m([
                    ("max_retries", i(5)),
                    ("base_delay", f(1.0)),
                    ("max_delay", f(60.0)),
                    ("exponential_base", f(1.5)),
                    ("jitter", f(0.05)),
                ])),
                ("tts_circuit", m([
                    ("failure_threshold", i(3)),
                    ("success_threshold", i(2)),
                    ("timeout_seconds", f(120.0)),
                    ("half_open_max_calls", i(2)),
                    ("window_seconds", f(120.0)),
                ])),
            ])),
        ])
    }
    // balanced：无覆盖
    return YamlValue.YMap(ArrayList<(String, YamlValue)>())
}

/// 获取预设配置（基线默认 + 覆盖）。未知预设抛 IllegalArgumentException。
public func getPreset(name: String): YamlValue {
    var known = false
    for (n in getPresetNames()) {
        if (n == name) {
            known = true
            break
        }
    }
    if (!known) {
        throw IllegalArgumentException("未知的预设: ${name}，可用预设: ${joinStr(getPresetNames())}")
    }
    return deepMerge(defaultConfig(), presetOverrides(name))
}
