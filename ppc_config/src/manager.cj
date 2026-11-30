package ppc_config
import ppc_utils.{deepMerge, fillMissing, atomicWriteBytes, readTextAuto, existsFile, ensureDirectory, parentDir, normalizePath}
import ppc_yaml.{YamlValue, YamlDocument, mapGet, renderScalar}
import std.collection.ArrayList
import std.env.getVariable
import std.fs.File
import std.process.executeWithOutput
import std.sync.Mutex
import ppc_core.runCatching

/*
 * ConfigManager —— 加载链 / 保存（注释保留）/ 点路径读写 / 热更新。
 *
 * 加载链（对齐 Python load_config_dict_from_file）：
 *   默认预设(balanced) → ppc5_config.ini 迁移 → config.yml 迁移+合并 → 临时覆盖
 *
 * 保存（对齐 save_config_to_file + ruamel 注释往返）：
 *   基于磁盘原文的 YamlDocument 逐路径改值（键/缩进/注释逐字节保留），
 *   新增键追加到所属段尾；原子落盘。
 */

public class ConfigManager {
    public static const APP_NAME = "PPC_NEXT"
    public static const CONFIG_FILENAME = "config.yml"

    private let mtx = Mutex()
    private let configDirPath: String
    private let configPathStr: String
    private let ppc5PathStr: String
    private let notifier = ConfigNotifier()
    private var config: YamlValue // 当前生效配置（合并后）
    private var rawDict: YamlValue // 磁盘原始配置（未知键保留）
    private var tempOverrides: YamlValue // 临时覆盖（不落盘）
    private var dirty = false
    private var lastFileText: String = "" // 热更新检测（内容比较，比秒级 mtime 更灵敏）

    public init(configDir!: String = "") {
        var dir = configDir
        if (dir.isEmpty()) {
            dir = ConfigManager.defaultConfigDir()
        }
        this.configDirPath = normalizePath(dir)
        this.configPathStr = "${this.configDirPath}/config.yml"
        this.ppc5PathStr = "${this.configDirPath}/ppc5_config.ini"
        ensureDirectory(this.configDirPath)
        this.config = defaultConfig()
        this.rawDict = YamlValue.YMap(ArrayList<(String, YamlValue)>())
        this.tempOverrides = YamlValue.YMap(ArrayList<(String, YamlValue)>())
        this.load()
    }

    /// 默认配置目录：XDG_CONFIG_HOME/ppc_next 或 ~/.config/ppc_next（对齐 Python 非 frozen 路径）
    public static func defaultConfigDir(): String {
        var base = ""
        if (let Some(xdg) <- getVariable("XDG_CONFIG_HOME")) {
            if (!xdg.isEmpty()) {
                base = xdg
            }
        }
        if (base.isEmpty()) {
            if (let Some(home) <- getVariable("HOME")) {
                base = "${home}/.config"
            }
        }
        if (base.isEmpty()) {
            base = "."
        }
        return "${base}/ppc_next"
    }

    // ------------------------------------------------------------------
    // 加载
    // ------------------------------------------------------------------

    public func load(): Unit {
        synchronized (mtx) {
            var cfg = getPreset("balanced")
            // PPC5 INI 迁移
            if (existsFile(ppc5PathStr)) {
                let migrated = migrateFromPpc5(ppc5PathStr)
                if (!isEmptyMap(migrated)) {
                    cfg = deepMerge(cfg, migrated)
                }
            }
            // config.yml
            if (existsFile(configPathStr)) {
                let r = readTextAuto(configPathStr)
                lastFileText = r.text
                var raw: YamlValue = YamlValue.YMap(ArrayList<(String, YamlValue)>())
                let parsed = parseYamlValue(r.text)
                match (parsed) {
                    case Some(v) => raw = dropLegacyTopSections(v)
                    case None => ()
                }
                rawDict = raw
                let migratedRaw = migrateYamlIfNeeded(raw)
                // F-1：rawDict 保存「迁移后」的语义，后续 save 才不会把旧版本号写回文件
                rawDict = migratedRaw
                cfg = deepMerge(cfg, migratedRaw)
            }
            // 临时覆盖
            if (!isEmptyMap(tempOverrides)) {
                cfg = deepMerge(cfg, tempOverrides)
            }
            // rate/pitch 规整（对齐 model_validator 归一化）
            cfg = normalizeRatePitch(cfg)
            config = cfg
        }
    }

    func normalizeRatePitch(cfg: YamlValue): YamlValue {
        var c = cfg
        match (pathGet(c, "tts.rate")) {
            case Some(YamlValue.YStr(v)) =>
                if (isValidRateFormat(v)) {
                    c = pathSet(c, "tts.rate", YamlValue.YStr(normalizeRate(v)))
                }
            case _ => ()
        }
        match (pathGet(c, "tts.pitch")) {
            case Some(YamlValue.YStr(v)) =>
                if (isValidPitchFormat(v)) {
                    c = pathSet(c, "tts.pitch", YamlValue.YStr(normalizePitch(v)))
                }
            case _ => ()
        }
        return c
    }

    /// 顶层剥离 12.x 已删除段（arch/features/webhook/rate_limit，对齐 model_validator before）
    func dropLegacyTopSections(v: YamlValue): YamlValue {
        let dead = ["arch", "features", "webhook", "rate_limit"]
        var out = ArrayList<(String, YamlValue)>([])
        match (v) {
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
                        out.add(p)
                    }
                }
            case _ => ()
        }
        return YamlValue.YMap(out)
    }

    // ------------------------------------------------------------------
    // 读写
    // ------------------------------------------------------------------

    /// 点路径读取（返回 YAML 值）
    public func get(path: String): ?YamlValue {
        synchronized (mtx) {
            return pathGet(config, path)
        }
    }

    public func getInt(path: String, dft: Int64): Int64 {
        synchronized (mtx) {
            return readInt(config, path, dft)
        }
    }

    public func getStr(path: String, dft: String): String {
        synchronized (mtx) {
            return readStr(config, path, dft)
        }
    }

    public func getBool(path: String, dft: Bool): Bool {
        synchronized (mtx) {
            return readBool(config, path, dft)
        }
    }

    public func getFloat(path: String, dft: Float64): Float64 {
        synchronized (mtx) {
            return readFloat(config, path, dft)
        }
    }

    public func getConfig(): YamlValue {
        synchronized (mtx) {
            return config
        }
    }

    /// 点路径设值；值未变化时跳过。返回是否成功。
    public func set(path: String, value: YamlValue, persist!: Bool = true, source!: String = "manual"): Bool {
        var event: ?ConfigChangeEvent = None
        var ok = false
        synchronized (mtx) {
            let oldOpt = pathGet(config, path)
            if (let Some(old) <- oldOpt) {
                if (yamlEq(old, value)) {
                    return true
                }
            }
            // F-1 修复：config 与 rawDict 分别函数式更新（原实现把 rawDict 的
            // 更新结果误赋给 config，导致预设默认值丢失且 rawDict 永不更新）
            config = pathSet(config, path, value)
            if (persist) {
                rawDict = pathSet(rawDict, path, value)
            }
            if (persist) {
                dirty = true
            } else {
                tempOverrides = pathSet(tempOverrides, path, value)
            }
            ok = true
            let oldStr = match (oldOpt) {
                case Some(o) => yamlToStr(o)
                case None => "<unset>"
            }
            event = Some(ConfigChangeEvent(path, oldStr, yamlToStr(value), nowMs(), source))
        }
        match (event) {
            case Some(e) =>
                notifier.record(e)
                notifier.notify(e)
            case None => ()
        }
        if (ok && persist) {
            return save()
        }
        return ok
    }

    /// 临时覆盖（不落盘，进程内生效）
    public func setTemp(path: String, value: YamlValue): Unit {
        synchronized (mtx) {
            tempOverrides = pathSet(tempOverrides, path, value)
            config = pathSet(config, path, value)
        }
    }

    public func resetTemp(): Unit {
        synchronized (mtx) {
            tempOverrides = YamlValue.YMap(ArrayList<(String, YamlValue)>())
        }
        this.load()
    }

    // ------------------------------------------------------------------
    // 预设 / 补丁
    // ------------------------------------------------------------------

    public func applyPreset(name: String): Bool {
        var known = false
        for (n in getPresetNames()) {
            if (n == name) {
                known = true
                break
            }
        }
        if (!known) {
            return false
        }
        synchronized (mtx) {
            let presetCfg = getPreset(name)
            let oldPreset = readStr(config, "tts.preset", "unknown")
            config = presetCfg
            rawDict = presetCfg
            dirty = true
        }
        let saved = save()
        if (saved) {
            let e = ConfigChangeEvent("*", "preset:unknown", "preset:${name}", nowMs(), "preset")
            notifier.record(e)
            notifier.notify(e)
        }
        return saved
    }

    /// 批量补丁：返回成功应用的键列表
    public func applyConfigPatch(patch: YamlValue): ArrayList<String> {
        let changed = ArrayList<String>([])
        match (patch) {
            case YamlValue.YMap(pairs) =>
                for (p in pairs) {
                    let r = runCatchingSet(p[0], p[1])
                    if (r) {
                        changed.add(p[0])
                    }
                }
            case _ => ()
        }
        return changed
    }

    func runCatchingSet(path: String, value: YamlValue): Bool {
        try {
            return this.set(path, value, source: "patch")
        } catch (_: Exception) {
            return false
        }
    }

    // ------------------------------------------------------------------
    // 保存（注释保留 + 原子落盘）
    // ------------------------------------------------------------------

    public func save(): Bool {
        synchronized (mtx) {
            try {
                var text = ""
                if (existsFile(configPathStr)) {
                    let r = readTextAuto(configPathStr)
                    let doc = YamlDocument(r.text)
                    // F-1：只回写「文件已有键 + 用户 set 的新键」（rawDict），
                    // 预设默认值不膨胀进用户文件；新键由 appendValue 段尾追加（保注释）。
                    // 临时覆盖（setTemp）不进 rawDict，天然不落盘。
                    text = applyConfigToDoc(doc, rawDict, "")
                } else {
                    text = renderYaml(config)
                }
                atomicWriteBytes(configPathStr, text.toArray())
                dirty = false
                lastFileText = text
                return true
            } catch (_: Exception) {
                return false
            }
        }
    }

    /// 递归把 cfg 中的标量值应用到文档（已有路径改值；F-1：新路径按段缩进追加落盘）
    func applyConfigToDoc(doc: YamlDocument, cfg: YamlValue, prefix: String): String {
        match (cfg) {
            case YamlValue.YMap(pairs) =>
                for (p in pairs) {
                    let path = if (prefix.isEmpty()) { p[0] } else { "${prefix}.${p[0]}" }
                    match (p[1]) {
                        case YamlValue.YMap(_) => applyConfigToDoc(doc, p[1], path)
                        case scalar =>
                            // 改值失败 = 文档中不存在该键 → 段尾/整段追加（保注释）。
                            // YSeq 等复杂值在文档往返中可能不兼容 → 逐键容错：
                            // 单键失败跳过（保留文件原值），不让整次 save 失败。
                            try {
                                if (!doc.setValue(path, scalar)) {
                                    doc.appendValue(path, scalar)
                                }
                            } catch (_: Exception) {
                                // 该键写回失败（复杂值/格式不兼容）→ 跳过
                            }
                    }
                }
            case _ => ()
        }
        return doc.toText()
    }

    // ------------------------------------------------------------------
    // 热更新（mtime 检测）
    // ------------------------------------------------------------------

    /// 检查磁盘内容；变化则重载。返回是否发生重载。
    /// （秒级 stat mtime 无法捕捉同秒改动，配置文件小，直接内容比较。）
    public func checkCache(): Bool {
        var need = false
        synchronized (mtx) {
            if (existsFile(configPathStr)) {
                let r = readTextAuto(configPathStr)
                if (r.text != lastFileText) {
                    need = true
                }
            }
        }
        if (need) {
            this.load()
        }
        return need
    }

    public func reload(): Unit {
        this.load()
    }

    // ------------------------------------------------------------------
    // 状态 / 监听
    // ------------------------------------------------------------------

    public func addListener(keyPattern: String, listener: ConfigChangeListener): Int64 {
        return notifier.addListener(keyPattern, listener)
    }

    public func getChangeHistory(limit!: Int64 = 50): ArrayList<ConfigChangeEvent> {
        return notifier.getHistory(limit: limit)
    }

    public func configDir(): String {
        return configDirPath
    }

    public func configPath(): String {
        return configPathStr
    }

    public func configSourceExists(): Bool {
        return existsFile(configPathStr)
    }

    public func isDirty(): Bool {
        synchronized (mtx) {
            return dirty
        }
    }
}

// ---------------------------------------------------------------------------
// 工具
// ---------------------------------------------------------------------------

func isEmptyMap(v: YamlValue): Bool {
    match (v) {
        case YamlValue.YMap(pairs) => return pairs.size == 0
        case _ => return true
    }
}

func yamlEq(a: YamlValue, b: YamlValue): Bool {
    return yamlToStr(a) == yamlToStr(b)
}

func yamlToStr(v: YamlValue): String {
    match (v) {
        case YamlValue.YStr(x) => return x
        case YamlValue.YInt(n) => return n.toString()
        case YamlValue.YFloat(x) => return x.toString()
        case YamlValue.YBool(x) => return x.toString()
        case YamlValue.YNull => return "null"
        case _ => return "<complex>"
    }
}

func nowMs(): Int64 {
    let r = runCatching {
        return executeWithOutput("date", ["+%s%3N"])
    }
    match (r) {
        case Ok((code, out, _)) =>
            if (code == 0) {
                let t = String.fromUtf8(out).trimAscii()
                var v = 0
                for (ch in t.toRuneArray()) {
                    if (ch >= r'0' && ch <= r'9') {
                        v = v * 10 + Int64(UInt32(ch) - UInt32(r'0'))
                    }
                }
                if (v > 0) {
                    return v
                }
            }
        case _ => ()
    }
    return 0
}

func mtimeMs(path: String): Int64 {
    let r = runCatching {
        return executeWithOutput("stat", ["-c", "%Y", path])
    }
    match (r) {
        case Ok((code, out, _)) =>
            if (code == 0) {
                let t = String.fromUtf8(out).trimAscii()
                var v = 0
                for (ch in t.toRuneArray()) {
                    if (ch >= r'0' && ch <= r'9') {
                        v = v * 10 + Int64(UInt32(ch) - UInt32(r'0'))
                    }
                }
                return v * 1000 // 秒 → 毫秒
            }
        case _ => ()
    }
    return 0
}

/// 解析 YAML 文本为 YamlValue（失败返回 None）
func parseYamlValue(text: String): ?YamlValue {
    try {
        return Some(YamlDocument(text).root())
    } catch (_: Exception) {
        return None
    }
}

/// 渲染 YamlValue 为 YAML 文本（无注释兜底路径，2 空格缩进）
func renderYaml(v: YamlValue): String {
    let sb = StringBuilder()
    renderYamlInto(sb, v, 0)
    return sb.toString()
}

func renderYamlInto(sb: StringBuilder, v: YamlValue, indent: Int64): Unit {
    let pad = "  ".repeatPad(indent)
    match (v) {
        case YamlValue.YMap(pairs) =>
            for (p in pairs) {
                match (p[1]) {
                    case YamlValue.YMap(_) =>
                        sb.append("${pad}${p[0]}:\n")
                        renderYamlInto(sb, p[1], indent + 1)
                    case YamlValue.YSeq(items) =>
                        if (items.size == 0) {
                            sb.append("${pad}${p[0]}: []\n")
                        } else {
                            sb.append("${pad}${p[0]}:\n")
                            for (it in items) {
                                sb.append("${pad}  - ${renderScalar(it)}\n")
                            }
                        }
                    case scalar =>
                        sb.append("${pad}${p[0]}: ${renderScalar(scalar)}\n")
                }
            }
        case _ => sb.append("${pad}${yamlToStr(v)}\n")
    }
}

extend String {
    func repeatPad(n: Int64): String {
        var sb = StringBuilder()
        for (_ in 0..n) {
            sb.append(this)
        }
        return sb.toString()
    }
}
