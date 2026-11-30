package ppc_config
import ppc_utils.{existsFile, readTextAuto, deepMerge}
import ppc_yaml.YamlValue
import std.collection.ArrayList

/*
 * 配置迁移（对齐 Python src/config/migration.py）
 * - PPC5 INI → v6：tts/split/performance/network 四段字段映射
 * - v8 → v9：版本戳升级 + _migrated_from 元数据
 * - v11 → v12：剥离死段 + 版本戳 + 元数据
 */

/// 版本归一化："11.0.0" / 11 / "11" → "11.0"（对齐 version_key）
public func versionKey(raw: YamlValue): String {
    match (raw) {
        case YamlValue.YStr(v) => return normalizeVersion(v)
        case YamlValue.YInt(n) => return normalizeVersion(n.toString())
        case _ => return ""
    }
}

func normalizeVersion(v: String): String {
    if (v.isEmpty()) {
        return ""
    }
    let parts = v.split(".")
    if (parts.size == 0) {
        return ""
    }
    return parts[0] + ".0"
}

/// 按 config.yml 的 version 字段决定是否执行迁移链（对齐 _migrate_yaml_if_needed）
public func migrateYamlIfNeeded(raw: YamlValue): YamlValue {
    if (isEmptyMap(raw)) {
        return raw
    }
    var ver = ""
    match (yamlMapGet(raw, "version")) {
        case Some(v) => ver = versionKey(v)
        case None => return raw
    }
    if (ver != "8.0" && ver != "11.0") {
        return raw
    }
    let migrated = migrateChain(raw, ver)
    if (isEmptyMap(migrated)) {
        return raw
    }
    return migrated
}

/// 迁移链：8.0 → 9.0（→ 11.0 无操作）→ 12.x
public func migrateChain(raw: YamlValue, fromVersion: String): YamlValue {
    var current = fromVersion
    var cfg = raw
    var guardCount = 0
    while (guardCount < 8) {
        guardCount += 1
        if (current == "8.0") {
            cfg = migrateV8ToV9(cfg)
            current = "9.0"
        } else if (current == "11.0") {
            cfg = migrateV11ToV12(cfg)
            current = "12.0"
        } else {
            break
        }
    }
    return cfg
}

/// v8 → v9：版本戳 + 元数据（对齐 migrate_v8_to_v9）
func migrateV8ToV9(v8: YamlValue): YamlValue {
    var out = setTopKey(v8, "version", YamlValue.YStr("9.0.0"))
    out = setTopKey(out, "_migrated_from", m([
        ("source", s("<config.yml>")),
        ("source_version", s("8.x")),
    ]))
    return out
}

/// v11 → v12：剥离死段 + 版本戳 + 元数据（对齐 migrate_v11_to_v12）
func migrateV11ToV12(v11: YamlValue): YamlValue {
    var out = v11
    let dead = ["features", "webhook", "rate_limit"]
    var kept = ArrayList<(String, YamlValue)>([])
    match (out) {
        case YamlValue.YMap(pairs) =>
            for (p in pairs) {
                var isDead = false
                for (d in dead) {
                    if (p[0] == d) {
                        isDead = true
                        break
                    }
                }
                if (!isDead) {
                    kept.add(p)
                }
            }
        case _ => ()
    }
    out = YamlValue.YMap(kept)
    var sourceVer = "11.x"
    match (yamlMapGet(v11, "version")) {
        case Some(YamlValue.YStr(v)) => sourceVer = v
        case Some(YamlValue.YInt(n)) => sourceVer = n.toString()
        case _ => ()
    }
    out = setTopKey(out, "version", s(PPC_CONFIG_VERSION))
    out = setTopKey(out, "_migrated_from", m([
        ("source", s("<config.yml>")),
        ("source_version", s(sourceVer)),
    ]))
    return out
}

/// PPC5 INI 迁移（对齐 migrate_v5_to_v6 + _convert_to_v6_format）
public func migrateFromPpc5(path: String): YamlValue {
    if (!existsFile(path)) {
        return YamlValue.YMap(ArrayList<(String, YamlValue)>())
    }
    let ini = parseIni(path)
    var cfg = defaultConfig()
    cfg = setTopKey(cfg, "version", s("9.0.0"))
    // tts 段
    let voice = iniGet(ini, "tts", "voice", "zh-CN-XiaoxiaoNeural")
    let concurrency = iniGetInt(ini, "tts", "concurrency", 8)
    let retries = iniGetInt(ini, "tts", "retries", 3)
    let timeout = iniGetInt(ini, "tts", "timeout", 90)
    let maxSeg = iniGetInt(ini, "tts", "max_segment_length", 2500)
    // 直接构造 v5 结果再深合并（对齐 Python _load_v5_config → _convert_to_v6_format）
    let ttsPatch = m([
        ("voice", s(voice)),
        ("concurrency", i(concurrency)),
        ("retries", i(retries)),
        ("timeout", i(timeout)),
        ("max_segment_length", i(maxSeg)),
    ])
    let splitEncFallback = iniGet(ini, "split", "encoding_fallback",
        "utf-8,gb18030,gbk,gb2312,utf-16")
    let encItems = ArrayList<YamlValue>([])
    for (e in splitEncFallback.split(",")) {
        encItems.add(s(e.trimAscii()))
    }
    let splitPatch = m([
        ("min_chapter_length", i(iniGetInt(ini, "split", "min_chapter_length", 100))),
        ("encoding_fallback", YamlValue.YSeq(encItems)),
    ])
    let perfPatch = m([
        ("max_file_cache_size", i(iniGetInt(ini, "performance", "max_file_cache_size", 100))),
    ])
    let netPatch = m([
        ("timeout", i(iniGetInt(ini, "network", "timeout", 5))),
    ])
    let patch = m([
        ("tts", ttsPatch),
        ("split", splitPatch),
        ("performance", perfPatch),
        ("network", netPatch),
    ])
    return deepMerge(cfg, patch)
}

// ---------------------------------------------------------------------------
// INI 解析（configparser 语义子集：[section] / key = value / # ; 注释）
// ---------------------------------------------------------------------------

type IniData = ArrayList<(String, ArrayList<(String, String)>)>

func parseIni(path: String): IniData {
    return parseIniImpl(path)
}

func parseIniImpl(path: String): IniData {
    let result: IniData = ArrayList<(String, ArrayList<(String, String)>)>([])
    let r = readTextAuto(path)
    var currentSection = ""
    var current = ArrayList<(String, String)>([])
    for (rawLine in r.text.split("\n")) {
        let line = rawLine.trimAscii()
        if (line.isEmpty() || line.startsWith("#") || line.startsWith(";")) {
            continue
        }
        if (line.startsWith("[") && line.endsWith("]")) {
            if (!currentSection.isEmpty()) {
                result.add((currentSection, current))
            }
            currentSection = line[1..line.size - 1]
            current = ArrayList<(String, String)>([])
            continue
        }
        match (line.indexOf("=")) {
            case Some(eq) =>
                let k = line[0..eq].trimAscii()
                let v = line[eq + 1..line.size].trimAscii()
                current.add((k, v))
            case None => ()
        }
    }
    if (!currentSection.isEmpty()) {
        result.add((currentSection, current))
    }
    return result
}

func iniGet(ini: IniData, section: String, key: String, dft: String): String {
    for (sec in ini) {
        if (sec[0] == section) {
            for (kv in sec[1]) {
                if (kv[0] == key) {
                    return kv[1]
                }
            }
        }
    }
    return dft
}

func iniGetInt(ini: IniData, section: String, key: String, dft: Int64): Int64 {
    let v = iniGet(ini, section, key, "")
    if (v.isEmpty()) {
        return dft
    }
    var n = 0
    for (r in v.toRuneArray()) {
        if (r < r'0' || r > r'9') {
            return dft
        }
        n = n * 10 + Int64(UInt32(r) - UInt32(r'0'))
    }
    return n
}

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------

func yamlMapGet(v: YamlValue, key: String): ?YamlValue {
    match (v) {
        case YamlValue.YMap(pairs) =>
            for (p in pairs) {
                if (p[0] == key) {
                    return Some(p[1])
                }
            }
            return None
        case _ => return None
    }
}

func setTopKey(v: YamlValue, key: String, value: YamlValue): YamlValue {
    var pairs = ArrayList<(String, YamlValue)>([])
    match (v) {
        case YamlValue.YMap(p) => pairs = p
        case _ => ()
    }
    var out = ArrayList<(String, YamlValue)>([])
    var replaced = false
    for (p in pairs) {
        if (p[0] == key) {
            out.add((key, value))
            replaced = true
        } else {
            out.add(p)
        }
    }
    if (!replaced) {
        out.add((key, value))
    }
    return YamlValue.YMap(out)
}

func sectionOf(v: YamlValue, key: String): YamlValue {
    match (yamlMapGet(v, key)) {
        case Some(sub) => return sub
        case None => return YamlValue.YMap(ArrayList<(String, YamlValue)>())
    }
}
