package ppc_extensions

/*
 * 扩展清单 manifest.yml（M5 / T5.1a）。
 *
 * 对齐 Python: src/extensions/manifest.py。
 *  - ExtensionManifest：清单数据类 + toMetadata()
 *  - readManifest(zip)：从 .ppcext zip 读取（ppc_zip.ZipReader）
 *  - readManifestFromDir(dir)：从已解压目录读取
 */

import std.collection.ArrayList
import std.fs.File
import std.fs.exists
import ppc_core.ExtensionException
import ppc_zip.ZipReader
import ppc_zip.ZipEntry
import ppc_yaml.YamlParser
import ppc_yaml.YamlValue
import ppc_yaml.mapGet
import ppc_cli_kit.PPC_VERSION

public class ExtensionManifest {
    public var name: String
    public var version: String = "1.0.0"
    public var description: String = ""
    public var author: String = ""
    public var extensionType: String = "tool_integration"
    public var entry: String = "extension.py"
    public var dependencies: ArrayList<String> = ArrayList<String>()
    public var minPpcVersion: String = PPC_VERSION
    public var tags: ArrayList<String> = ArrayList<String>()
    public var permissions: ArrayList<String> = ArrayList<String>()
    public var packageType: String = "python"
    public var entryPoint: String = ""
    public var requirements: ArrayList<String> = ArrayList<String>()
    public var allowedHosts: ArrayList<String> = ArrayList<String>()
    public var resourceLimits: ArrayList<(String, ExtConfigValue)> = ArrayList<(String, ExtConfigValue)>()
    public var sha256: String = ""

    public init(name: String) {
        this.name = name
    }

    // 转换为运行时元数据（无效权限/类型跳过，对齐 Python 行为）
    public func toMetadata(): ExtensionMetadata {
        let meta = ExtensionMetadata(name)
        meta.version = version
        meta.description = description
        meta.author = author
        match (ExtensionType.fromString(extensionType)) {
            case Some(t) => meta.extensionType = Some(t)
            case None => ()
        }
        for (t in tags) {
            meta.tags.add(t)
        }
        for (d in dependencies) {
            meta.dependencies.add(d)
        }
        for (p in permissions) {
            match (ExtensionPermission.fromString(p)) {
                case Some(pp) => meta.permissions.add(pp)
                case None => () // 无效权限跳过（对齐 Python 记 warning）
            }
        }
        meta.packageType = packageType
        meta.entryPoint = entryPoint
        for (r in requirements) {
            meta.requirements.add(r)
        }
        for (h in allowedHosts) {
            meta.allowedHosts.add(h)
        }
        for ((k, v) in resourceLimits) {
            meta.resourceLimits.add((k, v))
        }
        meta.sha256 = sha256
        return meta
    }
}

// ============================ YAML 取值辅助 ============================

func yScalarStr(v: YamlValue): ?String {
    match (v) {
        case YStr(s) => return Some(s)
        case YInt(n) => return Some("${n}")
        case YFloat(f) => return Some("${f}")
        case YBool(b) =>
            if (b) {
                return Some("true")
            }
            return Some("false")
        case _ => return None
    }
}

func yStrList(v: YamlValue): ArrayList<String> {
    let out = ArrayList<String>()
    match (v) {
        case YSeq(items) =>
            for (it in items) {
                match (yScalarStr(it)) {
                    case Some(s) => out.add(s)
                    case None => ()
                }
            }
        case YStr(s) => out.add(s) // 容错：单标量视为单元素
        case _ => ()
    }
    return out
}

func fieldStr(root: YamlValue, key: String): ?String {
    match (mapGet(root, key)) {
        case Some(v) => return yScalarStr(v)
        case None => return None
    }
}

// ============================ 构建 / 读取 ============================

// 从解析后的 YamlValue 构建 ExtensionManifest；name 缺失返回 None
public func buildManifest(root: YamlValue): ?ExtensionManifest {
    let nameOpt = fieldStr(root, "name")
    match (nameOpt) {
        case None => return None
        case Some(nm) =>
            let m = ExtensionManifest(nm)
            match (fieldStr(root, "version")) { case Some(s) => m.version = s case None => () }
            match (fieldStr(root, "description")) { case Some(s) => m.description = s case None => () }
            match (fieldStr(root, "author")) { case Some(s) => m.author = s case None => () }
            match (fieldStr(root, "extension_type")) { case Some(s) => m.extensionType = s case None => () }
            match (fieldStr(root, "entry")) { case Some(s) => m.entry = s case None => () }
            match (mapGet(root, "dependencies")) { case Some(v) => m.dependencies = yStrList(v) case None => () }
            match (fieldStr(root, "min_ppc_version")) { case Some(s) => m.minPpcVersion = s case None => () }
            match (mapGet(root, "tags")) { case Some(v) => m.tags = yStrList(v) case None => () }
            match (mapGet(root, "permissions")) { case Some(v) => m.permissions = yStrList(v) case None => () }
            match (fieldStr(root, "package_type")) { case Some(s) => m.packageType = s case None => () }
            match (fieldStr(root, "entry_point")) { case Some(s) => m.entryPoint = s case None => () }
            match (mapGet(root, "requirements")) { case Some(v) => m.requirements = yStrList(v) case None => () }
            match (mapGet(root, "allowed_hosts")) { case Some(v) => m.allowedHosts = yStrList(v) case None => () }
            match (fieldStr(root, "sha256")) { case Some(s) => m.sha256 = s case None => () }
            match (mapGet(root, "resource_limits")) {
                case Some(YMap(pairs)) =>
                    for ((k, v) in pairs) {
                        match (yScalarStr(v)) {
                            case Some(s) =>
                                if (s == "true" || s == "false") {
                                    m.resourceLimits.add((k, ECBool(s == "true")))
                                } else {
                                    m.resourceLimits.add((k, ECStr(s)))
                                }
                            case None => ()
                        }
                    }
                case _ => ()
            }
            return Some(m)
    }
}

// 从 zip（.ppcext）读取 manifest；缺失/无效抛 ExtensionException
public func readManifest(zipPath: String): ExtensionManifest {
    if (!exists(zipPath)) {
        throw ExtensionException("扩展包文件不存在: ${zipPath}")
    }
    let reader = ZipReader.readFrom(zipPath)
    var manifestEntry: ?ZipEntry = None
    for (e in reader.entries()) {
        // 兼容根级与任意前缀下的 manifest.yml
        var base = e.name
        match (base.lastIndexOf("/")) {
            case Some(idx) => base = base[idx + 1..base.size]
            case None => ()
        }
        if (base == "manifest.yml") {
            manifestEntry = Some(e)
            break
        }
    }
    match (manifestEntry) {
        case None => throw ExtensionException("扩展包中缺少 manifest.yml: ${zipPath}")
        case Some(entry) =>
            let text = String.fromUtf8(reader.extract(entry))
            let root = YamlParser(text).parse()
            match (buildManifest(root)) {
                case Some(m) => return m
                case None => throw ExtensionException("manifest.yml 缺少必填字段 'name': ${zipPath}")
            }
    }
}

// 从已解压目录读取 manifest；目录无效/清单缺失返回 None
public func readManifestFromDir(dirPath: String): ?ExtensionManifest {
    let manifestFile = dirPath + "/manifest.yml"
    if (!exists(manifestFile)) {
        return None
    }
    try {
        let text = String.fromUtf8(File.readFrom(manifestFile))
        let root = YamlParser(text).parse()
        return buildManifest(root)
    } catch (_: Exception) {
        return None
    }
}
