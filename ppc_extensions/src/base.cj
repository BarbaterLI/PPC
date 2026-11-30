package ppc_extensions

/*
 * 扩展基础类型（M5 / T5.1a）。
 *
 * 对齐 Python: src/extensions/base/{enums,core,hooks}.py。
 *  - ExtensionType / ExtensionPermission / SecurityLevel 枚举
 *  - ExtensionMetadata：扁平元数据（Python 侧另有 4 个冻结分组视图，
 *    仓颉侧以分组查询方法 provideIdentityView 等 sugar 形式提供）
 *  - ExtensionContext：钩子调用时传递的上下文
 *  - Extension：扩展基类（抽象 initialize/cleanup；生命周期/启用/配置
 *    钩子给默认空实现 —— 对齐 Python 的 Mixin 默认实现）
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.fs.Directory
import std.fs.File
import std.fs.exists
import std.fs.removeIfExists
import stdx.encoding.json.JsonValue
import stdx.encoding.json.JsonKind
import ppc_core.EventBus
import ppc_yaml.YamlParser
import ppc_yaml.YamlValue

// ============================ 枚举 ============================

public enum ExtensionType {
    | LoadBalanceStrategy
    | HealthCheckStrategy
    | TaskSchedulingStrategy
    | MetricsExporter
    | Executor
    | ToolIntegration
    | SplitStrategy
    | TextPreprocessor
    | TextPostprocessor
    | MetadataProvider
    | AudioConverter
    | TtsBackend

    public func code(): String {
        match (this) {
            case LoadBalanceStrategy => "load_balance_strategy"
            case HealthCheckStrategy => "health_check_strategy"
            case TaskSchedulingStrategy => "task_scheduling_strategy"
            case MetricsExporter => "metrics_exporter"
            case Executor => "executor"
            case ToolIntegration => "tool_integration"
            case SplitStrategy => "split_strategy"
            case TextPreprocessor => "text_preprocessor"
            case TextPostprocessor => "text_postprocessor"
            case MetadataProvider => "metadata_provider"
            case AudioConverter => "audio_converter"
            case TtsBackend => "tts_backend"
        }
    }

    public static func fromString(s: String): ?ExtensionType {
        match (s) {
            case "load_balance_strategy" => return Some(LoadBalanceStrategy)
            case "health_check_strategy" => return Some(HealthCheckStrategy)
            case "task_scheduling_strategy" => return Some(TaskSchedulingStrategy)
            case "metrics_exporter" => return Some(MetricsExporter)
            case "executor" => return Some(Executor)
            case "tool_integration" => return Some(ToolIntegration)
            case "split_strategy" => return Some(SplitStrategy)
            case "text_preprocessor" => return Some(TextPreprocessor)
            case "text_postprocessor" => return Some(TextPostprocessor)
            case "metadata_provider" => return Some(MetadataProvider)
            case "audio_converter" => return Some(AudioConverter)
            case "tts_backend" => return Some(TtsBackend)
            case _ => return None
        }
    }
}

public enum ExtensionPermission {
    | FilesystemRead
    | FilesystemWrite
    | FilesystemDelete
    | Network
    | Subprocess
    | ConfigRead
    | ConfigWrite
    | Exec

    public func code(): String {
        match (this) {
            case FilesystemRead => "filesystem_read"
            case FilesystemWrite => "filesystem_write"
            case FilesystemDelete => "filesystem_delete"
            case Network => "network"
            case Subprocess => "subprocess"
            case ConfigRead => "config_read"
            case ConfigWrite => "config_write"
            case Exec => "exec"
        }
    }

    public static func fromString(s: String): ?ExtensionPermission {
        match (s) {
            case "filesystem_read" => return Some(FilesystemRead)
            case "filesystem_write" => return Some(FilesystemWrite)
            case "filesystem_delete" => return Some(FilesystemDelete)
            case "network" => return Some(Network)
            case "subprocess" => return Some(Subprocess)
            case "config_read" => return Some(ConfigRead)
            case "config_write" => return Some(ConfigWrite)
            case "exec" => return Some(Exec)
            case _ => return None
        }
    }
}

public enum SecurityLevel {
    | Strict // 无权限操作直接拒绝
    | Warn   // 拒绝但仅告警
    | Allow  // 放行

    public func code(): String {
        match (this) {
            case Strict => "strict"
            case Warn => "warn"
            case Allow => "allow"
        }
    }
}

// ============================ 元数据 ============================

public struct MetadataIdentity {
    public let name: String
    public let version: String
    public let description: String
    public let author: String
    public let extensionType: ?ExtensionType
    public let tags: ArrayList<String>

    public init(name: String, version: String, description: String, author: String,
        extensionType: ?ExtensionType, tags: ArrayList<String>) {
        this.name = name
        this.version = version
        this.description = description
        this.author = author
        this.extensionType = extensionType
        this.tags = tags
    }
}

public struct MetadataSecurity {
    public let permissions: ArrayList<ExtensionPermission>
    public let allowedHosts: ArrayList<String>

    public init(permissions: ArrayList<ExtensionPermission>, allowedHosts: ArrayList<String>) {
        this.permissions = permissions
        this.allowedHosts = allowedHosts
    }
}

public struct MetadataPackaging {
    public let packageType: String
    public let entryPoint: String
    public let requirements: ArrayList<String>
    public let resourceLimits: ArrayList<(String, ExtConfigValue)> // 保序键值
    public let sha256: String

    public init(packageType: String, entryPoint: String, requirements: ArrayList<String>,
        resourceLimits: ArrayList<(String, ExtConfigValue)>, sha256: String) {
        this.packageType = packageType
        this.entryPoint = entryPoint
        this.requirements = requirements
        this.resourceLimits = resourceLimits
        this.sha256 = sha256
    }
}

// 扩展配置值（扁平标量；对齐 manifest 内联 config 的常见形态）
public enum ExtConfigValue {
    | ECStr(String)
    | ECInt(Int64)
    | ECBool(Bool)
}

public func ecText(v: ExtConfigValue): String {
    match (v) {
        case ECStr(s) => s
        case ECInt(n) => "${n}"
        case ECBool(b) => if (b) { "true" } else { "false" }
    }
}

public class ExtensionMetadata {
    public var name: String
    public var version: String = "1.0.0"
    public var description: String = ""
    public var author: String = ""
    public var extensionType: ?ExtensionType = None
    public var tags: ArrayList<String> = ArrayList<String>()
    public var config: ArrayList<(String, ExtConfigValue)> = ArrayList<(String, ExtConfigValue)>()
    public var dependencies: ArrayList<String> = ArrayList<String>()
    public var permissions: ArrayList<ExtensionPermission> = ArrayList<ExtensionPermission>()
    public var packageType: String = "python"
    public var entryPoint: String = ""
    public var requirements: ArrayList<String> = ArrayList<String>()
    public var allowedHosts: ArrayList<String> = ArrayList<String>()
    public var resourceLimits: ArrayList<(String, ExtConfigValue)> = ArrayList<(String, ExtConfigValue)>()
    public var sha256: String = ""

    public init(name: String) {
        this.name = name
    }

    public func identityView(): MetadataIdentity {
        MetadataIdentity(name, version, description, author, extensionType, tags)
    }

    public func securityView(): MetadataSecurity {
        MetadataSecurity(permissions, allowedHosts)
    }

    public func packagingView(): MetadataPackaging {
        MetadataPackaging(packageType, entryPoint, requirements, resourceLimits, sha256)
    }

    public func configGet(key: String): ?ExtConfigValue {
        for ((k, v) in config) {
            if (k == key) {
                return Some(v)
            }
        }
        return None
    }

    public func hasPermission(p: ExtensionPermission): Bool {
        for (x in permissions) {
            if (x.code() == p.code()) {
                return true
            }
        }
        return false
    }
}

// ============================ 扩展上下文 ============================

// 沙箱上下文在 sandbox.cj 中定义；此处前置声明使用接口避免循环依赖
public interface SandboxLike {
    // 沙箱是否允许某权限
    func hasPermission(p: ExtensionPermission): Bool
    // 安全读文件（越权抛异常）
    func safeReadFile(path: String): String
    // 安全写文件
    func safeWriteFile(path: String, content: String): Unit
    // 安全删除文件
    func safeDeleteFile(path: String): Unit
}

public class ExtensionContext {
    public let extensionDir: String
    public let dataDir: String
    public let sandbox: ?SandboxLike

    public init(extensionDir: String, dataDir: String, sandbox!: ?SandboxLike = None) {
        this.extensionDir = extensionDir
        this.dataDir = dataDir
        this.sandbox = sandbox
    }
}

// ============================ 扩展基类 ============================

public abstract class Extension {
    public let metadata: ExtensionMetadata
    protected var initialized: Bool = false
    protected var enabledState: Bool = true
    private var contextOpt: ?ExtensionContext = None
    // 事件总线（loader 注入；未注入时发布为 no-op —— fallback 原则）
    public var eventBus: ?EventBus = None

    public init(metadata: ExtensionMetadata) {
        this.metadata = metadata
    }

    public func context(): ?ExtensionContext {
        return contextOpt
    }

    public func setContext(ctx: ?ExtensionContext): Unit {
        this.contextOpt = ctx
    }

    public func isInitialized(): Bool {
        return initialized
    }

    public func isEnabled(): Bool {
        return enabledState
    }

    public func setEnabled(v: Bool): Unit {
        this.enabledState = v
    }

    // ---- 抽象方法（扩展作者必须实现）----
    // 抽象方法（无函数体，子类必须实现）
    public func initialize(): Unit
    public func cleanup(): Unit

    // ---- 生命周期钩子（默认空实现）----
    public open func beforeLoad(context: ExtensionContext): Unit {}
    public open func afterLoad(context: ExtensionContext): Unit {}
    public open func beforeExecute(context: ExtensionContext): Unit {}
    public open func afterExecute(context: ExtensionContext, result: ExtConfigValue): Unit {}
    public open func onError(context: ExtensionContext, error: Exception): Unit {}

    // ---- 启用/禁用钩子 ----
    public open func beforeEnable(context: ExtensionContext): Unit {}
    public open func onEnable(context: ExtensionContext): Unit {}
    public open func onDisable(context: ExtensionContext): Unit {}
    public open func afterDisable(context: ExtensionContext): Unit {}

    // ---- 配置钩子 ----
    public open func onConfigChange(context: ExtensionContext, config: ArrayList<(String, ExtConfigValue)>): Unit {}
    public open func getWebuiConfig(): ?ArrayList<(String, ExtConfigValue)> { return None }

    // ---- 数据目录与配置读写 ----

    // 扩展专属数据目录（extensions_data/<name>/，自动创建）
    public func getExtensionDataDir(): String {
        let dir = defaultDataDir() + "/" + metadata.name
        if (!exists(dir)) {
            Directory.create(dir, recursive: true)
        }
        return dir
    }

    // 从扩展数据目录加载 config.yml；旧 config.json 自动迁移（best-effort）
    public func loadConfig(): ArrayList<(String, ExtConfigValue)> {
        let dataDir = getExtensionDataDir()
        let configYml = dataDir + "/config.yml"
        let configJson = dataDir + "/config.json"
        if (exists(configYml)) {
            return readConfigFile(configYml, useYaml: true)
        }
        if (exists(configJson)) {
            let data = readConfigFile(configJson, useYaml: false)
            if (!data.isEmpty()) {
                migrateJsonToYml(configJson, configYml, data)
            }
            return data
        }
        return ArrayList<(String, ExtConfigValue)>()
    }

    func readConfigFile(path: String, useYaml!: Bool): ArrayList<(String, ExtConfigValue)> {
        let content: String
        match (contextOpt) {
            case Some(ctx) =>
                match (ctx.sandbox) {
                    case Some(sb) =>
                        try {
                            content = sb.safeReadFile(path)
                        } catch (_: Exception) {
                            return ArrayList<(String, ExtConfigValue)>()
                        }
                    case None =>
                        match (readAllText(path)) {
                            case Some(t) => content = t
                            case None => return ArrayList<(String, ExtConfigValue)>()
                        }
                }
            case None =>
                match (readAllText(path)) {
                    case Some(t) => content = t
                    case None => return ArrayList<(String, ExtConfigValue)>()
                }
        }
        if (useYaml) {
            return parseFlatYamlConfig(content)
        }
        return parseFlatJsonConfig(content)
    }

    func migrateJsonToYml(configJson: String, configYml: String,
        data: ArrayList<(String, ExtConfigValue)>): Unit {
        try {
            let sb = StringBuilder()
            for ((k, v) in data) {
                sb.append("${k}: ${ecText(v)}\n")
            }
            writeAllText(configYml, sb.toString())
            if (exists(configJson)) {
                removeIfExists(configJson)
            }
        } catch (_: Exception) {
            // best-effort 迁移：失败不影响已读取的数据
        }
    }

    // 保存配置到 config.yml（经由沙箱验证 FILESYSTEM_WRITE）
    public func saveConfig(config: ArrayList<(String, ExtConfigValue)>): Unit {
        let configFile = getExtensionDataDir() + "/config.yml"
        let sb = StringBuilder()
        for ((k, v) in config) {
            sb.append("${k}: ${ecText(v)}\n")
        }
        let content = sb.toString()
        match (contextOpt) {
            case Some(ctx) =>
                match (ctx.sandbox) {
                    case Some(sb2) =>
                        try {
                            sb2.safeWriteFile(configFile, content)
                        } catch (_: Exception) {}
                    case None => writeAllTextBestEffort(configFile, content)
                }
            case None => writeAllTextBestEffort(configFile, content)
        }
    }

    // 通过 EventBus 发布扩展事件
    public func publishEvent(eventType: String, data!: ArrayList<(String, String)> = ArrayList<(String, String)>()): Unit {
        match (eventBus) {
            case Some(bus) =>
                try {
                    let h = HashMap<String, String>()
                    for ((k, v) in data) {
                        h.add(k, v)
                    }
                    bus.publish("extension.${eventType}", data: h)
                } catch (_: Exception) {}
            case None => ()
        }
    }
}

// ============================ 内部工具 ============================

func readAllText(path: String): ?String {
    try {
        return Some(String.fromUtf8(File.readFrom(path)))
    } catch (_: Exception) {
        return None
    }
}

func writeAllText(path: String, content: String): Unit {
    File.writeTo(path, content.toArray())
}

func writeAllTextBestEffort(path: String, content: String): Unit {
    try {
        writeAllText(path, content)
    } catch (_: Exception) {}
}

// 平铺 YAML 配置解析（key: value；忽略注释/空行/嵌套）
func parseFlatYamlConfig(text: String): ArrayList<(String, ExtConfigValue)> {
    let out = ArrayList<(String, ExtConfigValue)>()
    try {
        let root = YamlParser(text).parse()
        match (root) {
            case YMap(pairs) =>
                for ((k, v) in pairs) {
                    out.add((k, yamlToConfigValue(v)))
                }
            case _ => ()
        }
    } catch (_: Exception) {}
    return out
}

func yamlToConfigValue(v: YamlValue): ExtConfigValue {
    match (v) {
        case YStr(s) => ECStr(s)
        case YInt(n) => ECInt(n)
        case YBool(b) => ECBool(b)
        case YFloat(f) => ECStr("${f}")
        case _ => ECStr("")
    }
}

// 平铺 JSON 配置解析（config.json 迁移路径）
func parseFlatJsonConfig(text: String): ArrayList<(String, ExtConfigValue)> {
    let out = ArrayList<(String, ExtConfigValue)>()
    if (text.isEmpty()) {
        return out
    }
    try {
        let parsed = JsonValue.fromStr(text)
        let obj = parsed.asObject()
        for ((k, v) in obj.getFields()) {
            match (v.kind()) {
                case JsonKind.JsString => out.add((k, ECStr(v.asString().getValue())))
                case JsonKind.JsInt => out.add((k, ECInt(v.asInt().getValue())))
                case JsonKind.JsBool => out.add((k, ECBool(v.asBool().getValue())))
                case _ => out.add((k, ECStr(v.toJsonString())))
            }
        }
    } catch (_: Exception) {}
    return out
}
