package ppc_config
import std.unittest.*
import std.unittest.testmacro
import std.fs.{File, exists, Directory}
import ppc_yaml.YamlValue
import std.process.executeWithOutput
import std.collection.ArrayList

func setupDir(name: String): String {
    let dir = "./testdata/tmp-config/${name}"
    if (!exists(dir)) {
        Directory.create(dir, recursive: true)
    }
    for (f in Directory.readFrom(dir)) {
        try {
            let p = f.path.toString()
            let (code, _, _) = executeWithOutput("rm", ["-f", p])
            code
        } catch (_: Exception) {}
    }
    return dir
}

@Test
func testDefaultConfigStructure() {
    let cfg = defaultConfig()
    @Assert(readStr(cfg, "version", ""), PPC_CONFIG_VERSION)
    @Assert(readStr(cfg, "tts.voice", ""), "zh-CN-XiaoxiaoNeural")
    @Assert(readInt(cfg, "tts.concurrency", 0), 8)
    @Assert(readInt(cfg, "tts.timeout_min", 0), 50)
    @Assert(readStr(cfg, "tts.rate", ""), "+0%")
    @Assert(readStr(cfg, "tts.timeout_mode", ""), "auto")
    @Assert(readBool(cfg, "tts.enable_segmentation", false), true)
    @Assert(readInt(cfg, "split.min_chapter_length", 0), 100)
    @Assert(readInt(cfg, "batch.max_size_mb", 0), 95)
    @Assert(readInt(cfg, "network.timeout", 0), 5)
    @Assert(readInt(cfg, "reliability.network_retry.max_retries", 0), 5)
    @Assert(readFloat(cfg, "reliability.tts_retry.base_delay", 0.0), 1.0)
    @Assert(readStr(cfg, "output.default_format", ""), "mp3")
    @Assert(readInt(cfg, "distributed.node_max_concurrency", 0), 4)
    @Assert(readStr(cfg, "fanqie.mirror", ""), "gh.llkk.cc")
    @Assert(readBool(cfg, "extensions.enabled", false), true)
    // 校验通过（默认值全部合法）
    @Assert(validateConfig(cfg).size, 0)
}

@Test
func testPresets() {
    // speed：并发 16、warning 日志、YunxiNeural
    let speed = getPreset("speed")
    @Assert(readInt(speed, "tts.concurrency", 0), 16)
    @Assert(readStr(speed, "core.log_level", ""), "warning")
    @Assert(readStr(speed, "tts.voice", ""), "zh-CN-YunxiNeural")
    @Assert(readStr(speed, "tts.preset", ""), "speed")
    @Assert(validateConfig(speed).size, 0)
    // balanced：基线默认
    let balanced = getPreset("balanced")
    @Assert(readInt(balanced, "tts.concurrency", 0), 8)
    @Assert(readStr(balanced, "tts.preset", ""), "balanced")
    // quality：并发 4、adaptive 超时
    let quality = getPreset("quality")
    @Assert(readInt(quality, "tts.concurrency", 0), 4)
    @Assert(readStr(quality, "tts.timeout_mode", ""), "adaptive")
    @Assert(readInt(quality, "reliability.tts_circuit.failure_threshold", 0), 3)
    @Assert(validateConfig(quality).size, 0)
    // 未知预设抛异常
    var threw = false
    try {
        getPreset("nope")
    } catch (_: Exception) {
        threw = true
    }
    @Assert(threw, true)
}

@Test
func testValidateDetectsErrors() {
    // rate 格式错误
    var cfg = pathSet(defaultConfig(), "tts.rate", YamlValue.YStr("fast"))
    @Assert(validateConfig(cfg).size > 0, true)
    // timeout_min > timeout_max
    cfg = pathSet(defaultConfig(), "tts.timeout_min", YamlValue.YInt(500))
    @Assert(validateConfig(cfg).size > 0, true)
    // 并发越界
    cfg = pathSet(defaultConfig(), "tts.concurrency", YamlValue.YInt(100))
    @Assert(validateConfig(cfg).size > 0, true)
    // 非法枚举
    cfg = pathSet(defaultConfig(), "core.log_level", YamlValue.YStr("verbose"))
    @Assert(validateConfig(cfg).size > 0, true)
    // 合法 rate "40%" 归一化后有效
    @Assert(isValidRateFormat("40%"), true)
    @Assert(isValidRateFormat("+40%"), true)
    @Assert(isValidRateFormat("-10%"), true)
    @Assert(isValidRateFormat("40"), false)
    @Assert(isValidPitchFormat("+20Hz"), true)
    @Assert(isValidPitchFormat("20HZ"), true)
    @Assert(isValidPitchFormat("20hz"), true)
    @Assert(isValidPitchFormat("+20"), false)
    // 归一化
    @Assert(normalizeRate("40%"), "+40%")
    @Assert(normalizeRate("-10%"), "-10%")
    @Assert(normalizePitch("20Hz"), "+20Hz")
}

@Test
func testAccessorPaths() {
    var cfg = defaultConfig()
    // set 新路径（自动建中间层）
    cfg = pathSet(cfg, "tts.merge_cut.subtitle_dir", YamlValue.YStr("/tmp/srt"))
    @Assert(readStr(cfg, "tts.merge_cut.subtitle_dir", ""), "/tmp/srt")
    // 原值不受影响
    @Assert(readInt(cfg, "tts.concurrency", 0), 8)
    // 顶层新键
    cfg = pathSet(cfg, "custom_top", YamlValue.YInt(42))
    @Assert(readInt(cfg, "custom_top", 0), 42)
    // get 不存在
    match (pathGet(cfg, "no.such.path")) {
        case None => @Assert(true, true)
        case Some(_) => @Assert(false, true)
    }
}

@Test
func testManagerLoadSaveReload() {
    let dir = setupDir("loadsave")
    // 写带注释的初始配置
    let initial = "# 主配置\nversion: \"12.0.1\"\ncore:\n  # 日志级别\n  log_level: info\n  progress_interval: 10\ntts:\n  voice: zh-CN-XiaoxiaoNeural\n  concurrency: 8\n"
    File.writeTo("${dir}/config.yml", initial.toArray())

    let mgr = ConfigManager(configDir: dir)
    @Assert(mgr.getInt("tts.concurrency", 0), 8)
    @Assert(mgr.getStr("core.log_level", ""), "info")

    // set 持久化
    let ok = mgr.set("tts.concurrency", YamlValue.YInt(12), source: "test")
    @Assert(ok, true)
    @Assert(mgr.getInt("tts.concurrency", 0), 12)

    // 文件内容：值已变 + 注释保留
    let saved = String.fromUtf8(File.readFrom("${dir}/config.yml"))
    @Assert(saved.contains("# 主配置"), true)
    @Assert(saved.contains("# 日志级别"), true)
    @Assert(saved.contains("concurrency: 12"), true)

    // 新实例重载（模拟重启）
    let mgr2 = ConfigManager(configDir: dir)
    @Assert(mgr2.getInt("tts.concurrency", 0), 12)
    @Assert(mgr2.getStr("tts.voice", ""), "zh-CN-XiaoxiaoNeural") // 未改值保留
}

@Test
func testManagerTempOverrideAndPreset() {
    let dir = setupDir("preset")
    let mgr = ConfigManager(configDir: dir)
    // 临时覆盖不落盘
    mgr.setTemp("tts.concurrency", YamlValue.YInt(99))
    @Assert(mgr.getInt("tts.concurrency", 0), 99)
    // resetTemp 恢复
    mgr.resetTemp()
    @Assert(mgr.getInt("tts.concurrency", 0), 8)
    // 预设切换
    let ok = mgr.applyPreset("speed")
    @Assert(ok, true)
    @Assert(mgr.getInt("tts.concurrency", 0), 16)
    @Assert(mgr.getStr("core.log_level", ""), "warning")
    // speed 预设落盘后重载仍生效
    let mgr3 = ConfigManager(configDir: dir)
    @Assert(mgr3.getInt("tts.concurrency", 0), 16)
}

@Test
func testManagerEvents() {
    let dir = setupDir("events")
    let mgr = ConfigManager(configDir: dir)
    let received = ArrayList<String>([])
    let _ = mgr.addListener("tts.*", { e =>
        received.add("${e.key}=${e.newValue}")
    })
    let ok = mgr.set("tts.rate", YamlValue.YStr("+25%"), source: "test")
    @Assert(ok, true)
    @Assert(received.size, 1)
    @Assert(received[0], "tts.rate=+25%")
    // 历史记录
    @Assert(mgr.getChangeHistory().size >= 1, true)
}

@Test
func testMigratePpc5Ini() {
    let dir = setupDir("ppc5")
    let ini = "[tts]\nvoice = zh-CN-YunyangNeural\nconcurrency = 6\nretries = 2\ntimeout = 60\n\n[split]\nmin_chapter_length = 200\nencoding_fallback = utf-8,gbk\n\n[network]\ntimeout = 9\n"
    File.writeTo("${dir}/ppc5_config.ini", ini.toArray())
    let migrated = migrateFromPpc5("${dir}/ppc5_config.ini")
    @Assert(readStr(migrated, "tts.voice", ""), "zh-CN-YunyangNeural")
    @Assert(readInt(migrated, "tts.concurrency", 0), 6)
    @Assert(readInt(migrated, "tts.retries", 0), 2)
    @Assert(readInt(migrated, "tts.timeout", 0), 60)
    @Assert(readInt(migrated, "split.min_chapter_length", 0), 200)
    @Assert(readInt(migrated, "network.timeout", 0), 9)
    match (pathGet(migrated, "split.encoding_fallback")) {
        case Some(YamlValue.YSeq(items)) => @Assert(Int64(items.size), 2)
        case _ => @Assert(false, true)
    }
    // INI 迁移后校验通过
    @Assert(validateConfig(migrated).size, 0)
}

@Test
func testMigrateYamlChain() {
    // v11 → v12：死段剥离 + 版本戳
    let v11 = m([
        ("version", s("11.0.3")),
        ("features", m([("x", b(true))])),
        ("webhook", m([("y", b(true))])),
        ("rate_limit", m([("z", i(1))])),
        ("tts", m([("concurrency", i(6))])),
    ])
    let out = migrateYamlIfNeeded(v11)
    @Assert(readStr(out, "version", ""), PPC_CONFIG_VERSION)
    @Assert(pathGet(out, "features").isNone(), true)
    @Assert(pathGet(out, "webhook").isNone(), true)
    @Assert(pathGet(out, "rate_limit").isNone(), true)
    @Assert(readInt(out, "tts.concurrency", 0), 6)
    match (pathGet(out, "_migrated_from")) {
        case Some(_) => @Assert(true, true)
        case None => @Assert(false, true)
    }
    // v8 → v9 → 12：版本链
    let v8 = m([
        ("version", s("8.2.1")),
        ("tts", m([("voice", s("zh-CN-YunyeNeural"))])),
    ])
    let out8 = migrateYamlIfNeeded(v8)
    @Assert(readStr(out8, "tts.voice", ""), "zh-CN-YunyeNeural")
    @Assert(pathGet(out8, "_migrated_from").isSome(), true)
    // 非 8/11 版本原样返回
    let v12 = m([("version", s("12.0.1")), ("tts", m([("concurrency", i(3))]))])
    let same = migrateYamlIfNeeded(v12)
    @Assert(readInt(same, "tts.concurrency", 0), 3)
}

@Test
func testManagerHotReload() {
    let dir = setupDir("hotreload")
    let initial = "version: \"12.0.1\"\ncore:\n  log_level: info\ntts:\n  voice: zh-CN-XiaoxiaoNeural\n  concurrency: 8\n"
    File.writeTo("${dir}/config.yml", initial.toArray())
    let mgr = ConfigManager(configDir: dir)
    @Assert(mgr.getInt("tts.concurrency", 0), 8)
    // 外部改文件（绕过 manager）
    let text = String.fromUtf8(File.readFrom("${dir}/config.yml"))
    let newText = text.replace("concurrency: 8", "concurrency: 21")
    File.writeTo("${dir}/config.yml", newText.toArray())
    // mtime 变化前缓存仍旧
    @Assert(mgr.checkCache(), true) // 检测到变化并重载
    @Assert(mgr.getInt("tts.concurrency", 0), 21)
    // 再次检查：无变化
    @Assert(mgr.checkCache(), false)
}

@Test
func testF1NewKeyPersist() {
    // F-1 回归（计划 P0-1 复现用例）：set 新键 → save → 文件出现该键 → 重载可读
    let dir = setupDir("f1-newkey")
    File.writeTo("${dir}/config.yml", "core:\n  log_level: info\n".toArray())
    let m = ConfigManager(configDir: dir)
    let ok = m.set("core.tmp_new_key", YamlValue.YStr("v1"))
    @Assert(ok, true)
    let saved = String.fromUtf8(File.readFrom("${dir}/config.yml"))
    @Assert(saved.contains("  tmp_new_key: v1"), true)
    @Assert(saved.contains("log_level: info"), true)
    let m2 = ConfigManager(configDir: dir)
    @Assert(m2.getStr("core.tmp_new_key", "<missing>"), "v1")
    let lines = saved.split("\n", removeEmpty: true)
    @Assert(lines[lines.size - 1], "  tmp_new_key: v1")
}

@Test
func testF1NestedNewSegment() {
    // F-1：中间段缺失（tts.extras.new_key）→ 在 tts 段尾补链
    let dir = setupDir("f1-nested")
    let initial = "# 顶部注释\ntts:\n  voice: zh-CN-XiaoxiaoNeural\n  concurrency: 8\n# 段间注释\noutput:\n  format: mp3\n"
    File.writeTo("${dir}/config.yml", initial.toArray())
    let m = ConfigManager(configDir: dir)
    @Assert(m.set("tts.extras.new_key", YamlValue.YInt(42)), true)
    let saved = String.fromUtf8(File.readFrom("${dir}/config.yml"))
    @Assert(saved.contains("  extras:"), true)
    @Assert(saved.contains("    new_key: 42"), true)
    @Assert(saved.contains("# 顶部注释"), true)
    @Assert(saved.contains("# 段间注释"), true)
    let m2 = ConfigManager(configDir: dir)
    @Assert(m2.getInt("tts.extras.new_key", 0), 42)
    @Assert(m2.getStr("tts.voice", ""), "zh-CN-XiaoxiaoNeural")
}

@Test
func testF1TopLevelNewSegment() {
    // F-1：顶级新段（不存在任何祖先）→ 文件末尾追加整链
    let dir = setupDir("f1-topseg")
    File.writeTo("${dir}/config.yml", "core:\n  log_level: info\n".toArray())
    let m = ConfigManager(configDir: dir)
    @Assert(m.set("webui2.port", YamlValue.YInt(8080)), true)
    let saved = String.fromUtf8(File.readFrom("${dir}/config.yml"))
    @Assert(saved.contains("webui2:"), true)
    @Assert(saved.contains("  port: 8080"), true)
    @Assert(saved.contains("log_level: info"), true)
    let m2 = ConfigManager(configDir: dir)
    @Assert(m2.getInt("webui2.port", 0), 8080)
}

@Test
func testF1TempNotPersisted() {
    // F-1 边界：临时覆盖不落盘（即使随后触发 save）
    let dir = setupDir("f1-temp")
    File.writeTo("${dir}/config.yml", "core:\n  log_level: info\n".toArray())
    let m = ConfigManager(configDir: dir)
    m.setTemp("core.log_level", YamlValue.YStr("debug"))
    @Assert(m.getStr("core.log_level", ""), "debug")
    m.set("core.progress_interval", YamlValue.YInt(5))
    let saved = String.fromUtf8(File.readFrom("${dir}/config.yml"))
    @Assert(saved.contains("debug"), false)
    @Assert(saved.contains("info"), true)
    @Assert(saved.contains("progress_interval: 5"), true)
}
