package ppc_extensions

/*
 * 扩展包管理（M5 / T5.1d）。
 *
 * 对齐 Python: src/extensions/package.py + package_ops.py + package_validation.py。
 *  - PackageValidationReport + validatePackage：8 项检查（含版本兼容与
 *    executable sha256 校验）
 *  - ExtensionInstaller：事务式安装（.tmp-/.old- 目录 + STRICT 扫描 +
 *    原子替换 + 失败回滚）
 *  - ExtensionUninstaller：白名单 + 越界校验 + 依赖检查卸载
 *  - ExtensionLister：已安装列表 / 详情 / .installed 标记
 *  - ExtensionPackageManager：门面
 */

import std.collection.ArrayList
import std.fs.Directory
import std.fs.File
import std.fs.FileInfo
import std.fs.Path
import std.fs.exists
import std.fs.rename
import std.regex.Regex
import std.time.DateTime
import std.env.getWorkingDirectory
import stdx.encoding.json.JsonValue
import ppc_zip.ZipEntry
import ppc_zip.ZipReader
import ppc_zip.ZipWriter
import ppc_yaml.YamlParser
import ppc_cli_kit.PPC_VERSION

// ============================ 验证报告 ============================

public class PackageValidationReport {
    public let errors = ArrayList<String>()
    public let warnings = ArrayList<String>()

    public func isValid(): Bool {
        return errors.isEmpty()
    }

    public func messages(): ArrayList<String> {
        let out = ArrayList<String>()
        for (e in errors) {
            out.add(e)
        }
        for (w in warnings) {
            out.add(w)
        }
        return out
    }
}

// 宽松版本解析：数字段 + 可选后缀（git tag 风格逐段剥 -xxx 重试）
// 返回 (主干数字段, 全文)；无法解析返回 None
func parseVersionLenient(raw: String): ?ArrayList<Int64> {
    var text = raw.trimAscii()
    if (text.isEmpty()) {
        return None
    }
    var candidates = ArrayList<String>()
    candidates.add(text)
    while (text.contains("-")) {
        match (text.lastIndexOf("-")) {
            case Some(i) =>
                text = text[0..i]
                candidates.add(text)
            case None => break
        }
    }
    for (cand in candidates) {
        var ver = cand
        // 剥离后缀段（-rc1 等）
        match (ver.indexOf("-")) {
            case Some(i) => ver = ver[0..i]
            case None => ()
        }
        let segs = parseDotted(ver)
        if (segs.isSome()) {
            return segs
        }
    }
    return None
}

func parseDotted(s: String): ?ArrayList<Int64> {
    if (s.isEmpty()) {
        return None
    }
    let segs = ArrayList<Int64>()
    for (part in s.split(".")) {
        var n: Int64 = 0
        var ok = !part.isEmpty()
        for (ch in part.toArray()) {
            if (ch < 0x30 || ch > 0x39) {
                ok = false
                break
            }
            n = n * 10 + Int64(ch - 0x30)
        }
        if (!ok) {
            return None
        }
        segs.add(n)
    }
    return Some(segs)
}

// a < b 返回 -1；a > b 返回 1；相等返回 0
func compareVersions(a: ArrayList<Int64>, b: ArrayList<Int64>): Int64 {
    let n = if (a.size > b.size) { a.size } else { b.size }
    for (i in 0..n) {
        let x = if (Int64(i) < a.size) { a[i] } else { 0 }
        let y = if (Int64(i) < b.size) { b[i] } else { 0 }
        if (x < y) {
            return -1
        }
        if (x > y) {
            return 1
        }
    }
    return 0
}

let SAFE_NAME_RE = Regex("^[A-Za-z0-9_-]+$", [])
let HEX64_RE = Regex("^[0-9a-fA-F]{64}$", [])

func isSafeExtName(name: String): Bool {
    return SAFE_NAME_RE.matches(name)
}

// ============================ 验证 ============================

public func validatePackage(zipPath: String): PackageValidationReport {
    let report = PackageValidationReport()
    if (!exists(zipPath)) {
        report.errors.add("扩展包文件不存在: ${zipPath}")
        return report
    }
    // zip 可打开性
    let reader: ZipReader
    try {
        reader = ZipReader.readFrom(zipPath)
    } catch (_: Exception) {
        report.errors.add("文件不是有效的 zip 包: ${zipPath}")
        return report
    }
    let entries = reader.entries()
    if (entries.isEmpty()) {
        report.errors.add("扩展包为空: ${zipPath}")
        return report
    }
    // manifest 存在
    var manifestEntry: ?ZipEntry = None
    for (e in entries) {
        var base = e.name
        match (base.lastIndexOf("/")) {
            case Some(i) => base = base[(i + 1)..base.size]
            case None => ()
        }
        if (base == "manifest.yml") {
            manifestEntry = Some(e)
            break
        }
    }
    match (manifestEntry) {
        case None =>
            report.errors.add("扩展包中缺少 manifest.yml")
            return report
        case Some(me) =>
            // manifest 可解析
            let manifestOpt: ?ExtensionManifest
            try {
                let text = String.fromUtf8(reader.extract(me))
                let root = YamlParser(text).parse()
                manifestOpt = buildManifest(root)
            } catch (_: Exception) {
                report.errors.add("manifest.yml 解析失败")
                return report
            }
            let manifest: ExtensionManifest
            match (manifestOpt) {
                case Some(m) => manifest = m
                case None =>
                    report.errors.add("manifest.yml 内容无效，期望字典类型")
                    return report
            }
            // 必填字段（name 已由 buildManifest 校验；version/entry 有默认值——
            // 对齐 Python：字段缺失才报错。此处显式检查原文）
            let rawText = String.fromUtf8(reader.extract(me))
            for (fld in ["name", "version", "entry"]) {
                var found = false
                for (ln in rawText.split("\n")) {
                    if (ln.trimAscii().startsWith("${fld}:")) {
                        found = true
                        break
                    }
                }
                if (!found) {
                    report.errors.add("manifest.yml 缺少必填字段 '${fld}'")
                }
            }
            if (!report.errors.isEmpty()) {
                return report
            }
            // 名称格式
            if (!isSafeExtName(manifest.name)) {
                report.errors.add("Invalid extension name: must contain only alphanumeric, underscore, and hyphen characters")
            }
            // entry 文件存在
            var entryFound = false
            for (e in entries) {
                var base = e.name
                match (base.lastIndexOf("/")) {
                    case Some(i) => base = base[(i + 1)..base.size]
                    case None => ()
                }
                if (base == manifest.entry) {
                    entryFound = true
                    break
                }
            }
            if (!entryFound) {
                report.errors.add("入口文件 '${manifest.entry}' 在扩展包中不存在")
            }
            // 版本兼容
            let currentOpt = parseVersionLenient(PPC_VERSION)
            let requiredOpt = parseVersionLenient(manifest.minPpcVersion)
            match (currentOpt) {
                case None =>
                    report.errors.add("min_ppc_version 版本号格式无效（当前版本 ${PPC_VERSION}）")
                case Some(cur) =>
                    match (requiredOpt) {
                        case None =>
                            report.errors.add("min_ppc_version 版本号格式无效: '${manifest.minPpcVersion}'（当前版本 ${PPC_VERSION}）")
                        case Some(req) =>
                            if (compareVersions(cur, req) < 0) {
                                report.errors.add("当前 PPC_NEXT 版本 ${PPC_VERSION} 低于扩展要求的最低版本 ${manifest.minPpcVersion}")
                            }
                    }
            }
            // package_type / entry_point / sha256
            if (manifest.packageType != "python" && manifest.packageType != "executable") {
                report.errors.add("无效的 package_type '${manifest.packageType}'，必须为 'python' 或 'executable'")
            }
            if (!manifest.entryPoint.isEmpty()) {
                match (manifest.entryPoint.indexOf(":")) {
                    case None =>
                        report.errors.add("entry_point 格式无效 '${manifest.entryPoint}'，必须为 'module:ClassName'")
                    case Some(i) =>
                        if (i == 0 || i == manifest.entryPoint.size - 1) {
                            report.errors.add("entry_point 格式无效 '${manifest.entryPoint}'，module 与 ClassName 均不能为空")
                        }
                }
            }
            if (manifest.packageType == "executable") {
                if (manifest.entryPoint.isEmpty()) {
                    report.errors.add("executable 类型扩展必须提供 entry_point 字段")
                }
                if (manifest.sha256.isEmpty()) {
                    report.errors.add("executable 类型扩展必须提供 sha256 字段")
                } else if (manifest.sha256.size != 64) {
                    report.errors.add("sha256 长度必须为 64 个十六进制字符，当前长度 ${manifest.sha256.size}")
                } else if (!HEX64_RE.matches(manifest.sha256)) {
                    report.errors.add("sha256 必须仅包含十六进制字符 (0-9, a-f, A-F)")
                }
            }
            // 推荐项警告
            if (manifest.packageType == "python") {
                var hasReq = false
                for (e in entries) {
                    if (baseOf(e.name) == "requirements.txt") {
                        hasReq = true
                        break
                    }
                }
                if (!hasReq) {
                    report.warnings.add("WARNING: requirements.txt not found in python extension package (recommended)")
                }
            }
            var hasCfg = false
            for (e in entries) {
                if (baseOf(e.name) == "config.yml") {
                    hasCfg = true
                    break
                }
            }
            if (!hasCfg) {
                report.warnings.add("WARNING: config.yml not found in package (recommended)")
            }
            return report
    }
}

func baseOf(name: String): String {
    match (name.lastIndexOf("/")) {
        case Some(i) => return name[(i + 1)..name.size]
        case None => return name
    }
}

// ============================ 安装结果 ============================

public class InstallResult {
    public let success: Bool
    public let name: String
    public let version: String
    public let error: ?String

    public init(success: Bool, name: String, version: String, error!: ?String = None) {
        this.success = success
        this.name = name
        this.version = version
        this.error = error
    }
}

// ============================ 安装器 ============================

public class ExtensionInstaller {
    let extensionsDir: String

    public init(extensionsDir: String) {
        this.extensionsDir = extensionsDir
    }

    // 事务式安装：.tmp- 解压 → STRICT 扫描 → 原子替换 → .old- 清理/回滚
    public func install(zipPath: String, force!: Bool = false): InstallResult {
        let report = validatePackage(zipPath)
        if (!report.isValid()) {
            var msg = StringBuilder()
            msg.append("包验证失败: ")
            var first = true
            for (m in report.messages()) {
                if (!first) {
                    msg.append("; ")
                }
                first = false
                msg.append(m)
            }
            return InstallResult(false, "", "", error: Some(msg.toString()))
        }
        let manifest: ExtensionManifest
        try {
            manifest = readManifest(zipPath)
        } catch (e: Exception) {
            return InstallResult(false, "", "", error: Some(e.message))
        }
        if (!isSafeExtName(manifest.name)) {
            return InstallResult(false, manifest.name, manifest.version,
                error: Some("非法扩展名: '${manifest.name}'（只允许字母/数字/下划线/连字符）"))
        }
        ensureDir(extensionsDir)
        let targetDir = extensionsDir + "/" + manifest.name
        if (exists(targetDir) && !force) {
            return InstallResult(false, manifest.name, manifest.version,
                error: Some("扩展 '${manifest.name}' 已安装，使用 force 覆盖"))
        }
        // 事务目录（discovery 跳过 "." 开头，半装状态不可见）
        let token = randomToken()
        let tmpDir = extensionsDir + "/.tmp-${manifest.name}-${token}"
        let backupDir = extensionsDir + "/.old-${manifest.name}-${token}"
        var movedAside = false
        try {
            Directory.create(tmpDir, recursive: true)
            extractPackage(zipPath, tmpDir)
            writeInstalledMarker(tmpDir, manifest.name, manifest.version, zipPath)
            // 安装期强制 STRICT 扫描
            match (scanInstall(tmpDir, manifest)) {
                case Some(blocked) =>
                    rmrf(tmpDir)
                    return InstallResult(false, manifest.name, manifest.version,
                        error: Some("安全扫描未通过，已拒绝安装: ${blocked}"))
                case None => ()
            }
            if (exists(targetDir)) {
                rename(targetDir, to: backupDir)
                movedAside = true
            }
            rename(tmpDir, to: targetDir)
            if (movedAside) {
                rmrf(backupDir)
            }
            return InstallResult(true, manifest.name, manifest.version)
        } catch (e: Exception) {
            rmrf(tmpDir)
            if (movedAside) {
                try {
                    rename(backupDir, to: targetDir)
                } catch (_: Exception) {}
            }
            return InstallResult(false, manifest.name, manifest.version, error: Some(e.message))
        }
    }

    func scanInstall(tmpDir: String, manifest: ExtensionManifest): ?String {
        let declared = ArrayList<String>()
        for (p in manifest.permissions) {
            declared.add(p)
        }
        let coordinator = SecurityScanCoordinator()
        return coordinator.scanPackage(tmpDir, declared, SecurityLevel.Strict)
    }

    // 解压（剥首段前缀；拒绝路径穿越条目）
    func extractPackage(zipPath: String, targetDir: String): Unit {
        let reader = ZipReader.readFrom(zipPath)
        for (e in reader.entries()) {
            if (e.isDir) {
                continue
            }
            var rel = e.name
            // 剥离 zip 内顶层前缀（包目录或直接根级）
            match (rel.indexOf("/")) {
                case Some(i) =>
                    let rest = rel[(i + 1)..rel.size]
                    if (!rest.isEmpty()) {
                        rel = rest
                    }
                case None => ()
            }
            // 路径穿越拒绝
            if (rel.startsWith("/") || rel.contains("..")) {
                continue
            }
            let dest = targetDir + "/" + rel
            match (dest.lastIndexOf("/")) {
                case Some(i) =>
                    let parent = dest[0..i]
                    if (!exists(parent)) {
                        Directory.create(parent, recursive: true)
                    }
                case None => ()
            }
            File.writeTo(dest, reader.extract(e))
        }
    }

    func writeInstalledMarker(extDir: String, name: String, version: String, source: String): Unit {
        let marker = "{\"name\":\"${auditJsonEscape(name)}\",\"version\":\"${auditJsonEscape(version)}\"" +
            ",\"installed_at\":\"${nowIso()}\",\"source\":\"${auditJsonEscape(source)}\"}"
        File.writeTo(extDir + "/.installed", marker.toArray())
    }

    // 创建扩展模板并打包 .ppcext.zip（返回 zip 路径；失败返回 None）
    public func createTemplate(name: String, outputDir!: ?String = None): ?String {
        if (!isSafeExtName(name)) {
            return None
        }
        let outDir = match (outputDir) {
            case Some(d) => d
            case None => getWorkingDirectoryDefault()
        }
        ensureDir(outDir)
        let classBase = toCamelCase(name)
        let manifestContent = StringBuilder()
        manifestContent.append("name: ${name}\n")
        manifestContent.append("version: 1.0.0\n")
        manifestContent.append("description: ${name} 扩展\n")
        manifestContent.append("author: \"\"\n")
        manifestContent.append("extension_type: tool_integration\n")
        manifestContent.append("entry: extension.py\n")
        manifestContent.append("dependencies: []\n")
        manifestContent.append("min_ppc_version: \"${PPC_VERSION}\"\n")
        manifestContent.append("tags: []\n")
        manifestContent.append("permissions: []\n")
        let ext = StringBuilder()
        ext.append("\"\"\"${name} 扩展\"\"\"\n\n")
        ext.append("from src.extensions.base import Extension, ExtensionMetadata, ExtensionType\n\n\n")
        ext.append("class ${classBase}Extension(Extension):\n")
        ext.append("    def __init__(self):\n")
        ext.append("        metadata = ExtensionMetadata(\n")
        ext.append("            name=\"${name}\",\n")
        ext.append("            version=\"1.0.0\",\n")
        ext.append("            description=\"${name} 扩展\",\n")
        ext.append("            extension_type=ExtensionType.TOOL_INTEGRATION,\n")
        ext.append("        )\n")
        ext.append("        super().__init__(metadata)\n\n")
        ext.append("    async def initialize(self) -> None:\n")
        ext.append("        pass\n\n")
        ext.append("    async def cleanup(self) -> None:\n")
        ext.append("        pass\n\n\n")
        ext.append("extension = ${classBase}Extension()\n")
        let zipPath = outDir + "/${name}.ppcext.zip"
        try {
            let writer = ZipWriter(zipPath)
            writer.open()
            writer.addEntry("manifest.yml", manifestContent.toString().toArray())
            writer.addEntry("extension.py", ext.toString().toArray())
            writer.finish()
            return Some(zipPath)
        } catch (_: Exception) {
            return None
        }
    }
}

func randomToken(): String {
    // 时间戳低 32 位 + 进程号 → 8 hex 字符（对齐 Python uuid4().hex[:8] 用途）
    let ms = nowMsExt()
    let pid = readPidExt()
    let v = UInt64(ms & 0xFFFFFFFF) ^ (UInt64(pid) << 16)
    return hex8(v)
}

func hex8(v: UInt64): String {
    let digits = "0123456789abcdef".toArray()
    let sb = StringBuilder()
    var i = 7
    while (i >= 0) {
        sb.append(digits[Int64((v >> (i * 4)) & 0xF)])
        i -= 1
    }
    return sb.toString()
}

func nowMsExt(): Int64 {
    return DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()
}

func readPidExt(): Int64 {
    try {
        let stat = String.fromUtf8(File.readFrom("/proc/self/stat"))
        match (stat.indexOf(" ")) {
            case Some(i) =>
                let pidStr = stat[0..i]
                match (parseInt(pidStr)) {
                    case Some(n) => return n
                    case None => return 0
                }
            case None => return 0
        }
    } catch (_: Exception) {
        return 0
    }
}

func parseInt(s: String): ?Int64 {
    if (s.isEmpty()) {
        return None
    }
    var n: Int64 = 0
    for (ch in s.toArray()) {
        if (ch < 0x30 || ch > 0x39) {
            return None
        }
        n = n * 10 + Int64(ch - 0x30)
    }
    return Some(n)
}

func getWorkingDirectoryDefault(): String {
    return getWorkingDirectory().toString()
}

func toCamelCase(name: String): String {
    let sb = StringBuilder()
    var upperNext = true
    for (ch in name.toArray()) {
        if (ch == 0x5F || ch == 0x2D) { // _ -
            upperNext = true
            continue
        }
        var c = ch
        if (upperNext && c >= 0x61 && c <= 0x7A) {
            c -= 0x20
        }
        sb.append(Rune(UInt32(c)))
        upperNext = false
    }
    return sb.toString()
}

// ============================ 卸载器 ============================

public class ExtensionUninstaller {
    let extensionsDir: String

    public init(extensionsDir: String) {
        this.extensionsDir = extensionsDir
    }

    public func uninstall(name: String, force!: Bool = false): InstallResult {
        if (!isSafeExtName(name)) {
            return InstallResult(false, name, "", error: Some("非法扩展名: '${name}'"))
        }
        let targetDir = extensionsDir + "/" + name
        // 越界校验（词法规范化后必须仍在 extensionsDir 下）
        let normalized = sandboxNormalize(targetDir, "/")
        if (!pathWithin(normalized, sandboxNormalize(extensionsDir, "/")) || normalized == sandboxNormalize(extensionsDir, "/")) {
            return InstallResult(false, name, "", error: Some("扩展名越界: '${name}'"))
        }
        if (!exists(targetDir)) {
            return InstallResult(false, name, "", error: Some("扩展 '${name}' 未安装"))
        }
        if (!force) {
            let dependents = findDependents(name)
            if (!dependents.isEmpty()) {
                var msg = StringBuilder()
                msg.append("扩展 '${name}' 被以下扩展依赖: ")
                var first = true
                for (d in dependents) {
                    if (!first) {
                        msg.append(", ")
                    }
                    first = false
                    msg.append(d)
                }
                msg.append("，使用 force 强制卸载")
                return InstallResult(false, name, "", error: Some(msg.toString()))
            }
        }
        rmrf(targetDir)
        return InstallResult(true, name, "")
    }

    // 依赖方查找（返回依赖该扩展的扩展名列表）
    public func findDependents(name: String): ArrayList<String> {
        let out = ArrayList<String>()
        for (d in listChildDirs(extensionsDir)) {
            let dirName = baseOf(d)
            if (dirName == name) {
                continue
            }
            match (readManifestFromDir(d)) {
                case Some(m) =>
                    if (strListHas(m.dependencies, name)) {
                        out.add(m.name)
                    }
                case None => ()
            }
        }
        return out
    }
}

func listChildDirs(dir: String): ArrayList<String> {
    let out = ArrayList<String>()
    if (!exists(dir)) {
        return out
    }
    try {
        var entries = ArrayList<FileInfo>()
        for (e in Directory.readFrom(dir)) {
            entries.add(e)
        }
        var i = 1
        while (i < entries.size) {
            var j = i
            while (j > 0 && entries[j - 1].name > entries[j].name) {
                let t = entries[j - 1]
                entries[j - 1] = entries[j]
                entries[j] = t
                j -= 1
            }
            i += 1
        }
        for (e in entries) {
            if (e.isDirectory()) {
                out.add(dir + "/" + e.name)
            }
        }
    } catch (_: Exception) {}
    return out
}

// ============================ 列表器 ============================

public class InstalledExtInfo {
    public let name: String
    public let version: String
    public let extType: String
    public let enabled: Bool
    public let path: String

    public init(name: String, version: String, extType: String, enabled: Bool, path: String) {
        this.name = name
        this.version = version
        this.extType = extType
        this.enabled = enabled
        this.path = path
    }
}

public class InstalledMarkerInfo {
    public let name: String
    public let version: String
    public let installedAt: String
    public let source: String
    public let path: String

    public init(name: String, version: String, installedAt: String, source: String, path: String) {
        this.name = name
        this.version = version
        this.installedAt = installedAt
        this.source = source
        this.path = path
    }
}

public class ExtensionLister {
    let extensionsDir: String

    public init(extensionsDir: String) {
        this.extensionsDir = extensionsDir
    }

    // 列出所有已安装扩展（.disabled 标记决定 enabled）
    public func listPackages(): ArrayList<InstalledExtInfo> {
        let out = ArrayList<InstalledExtInfo>()
        for (d in listChildDirs(extensionsDir)) {
            let dirName = baseOf(d)
            if (dirName.startsWith("_") || dirName.startsWith(".")) {
                continue
            }
            match (readManifestFromDir(d)) {
                case Some(m) =>
                    let enabled = !exists(d + "/.disabled")
                    out.add(InstalledExtInfo(m.name, m.version, m.extensionType, enabled, d))
                case None => ()
            }
        }
        return out
    }

    // .installed 标记列表
    public func listInstalled(): ArrayList<InstalledMarkerInfo> {
        let out = ArrayList<InstalledMarkerInfo>()
        for (d in listChildDirs(extensionsDir)) {
            let dirName = baseOf(d)
            if (dirName.startsWith("_") || dirName.startsWith(".")) {
                continue
            }
            match (readInstalledMarker(d)) {
                case Some((name, version, installedAt, source)) =>
                    out.add(InstalledMarkerInfo(name, version, installedAt, source, d))
                case None => ()
            }
        }
        return out
    }

    public func readInstalledMarker(extDir: String): ?(String, String, String, String) {
        let markerFile = extDir + "/.installed"
        if (!exists(markerFile)) {
            return None
        }
        try {
            let j = JsonValue.fromStr(String.fromUtf8(File.readFrom(markerFile))).asObject()
            var name = baseOf(extDir)
            var version = "1.0.0"
            var installedAt = ""
            var source = ""
            match (j.get("name")) {
                case Some(v) => name = v.asString().getValue()
                case None => ()
            }
            match (j.get("version")) {
                case Some(v) => version = v.asString().getValue()
                case None => ()
            }
            match (j.get("installed_at")) {
                case Some(v) => installedAt = v.asString().getValue()
                case None => ()
            }
            match (j.get("source")) {
                case Some(v) => source = v.asString().getValue()
                case None => ()
            }
            return Some((name, version, installedAt, source))
        } catch (_: Exception) {
            return None
        }
    }
}

// ============================ 门面 ============================

public class ExtensionPackageManager {
    public let extensionsDir: String
    private let installer: ExtensionInstaller
    private let uninstaller: ExtensionUninstaller
    private let lister: ExtensionLister

    public init(extensionsDir!: ?String = None) {
        match (extensionsDir) {
            case Some(d) => this.extensionsDir = d
            case None => this.extensionsDir = defaultUserExtensionsDir()
        }
        this.installer = ExtensionInstaller(this.extensionsDir)
        this.uninstaller = ExtensionUninstaller(this.extensionsDir)
        this.lister = ExtensionLister(this.extensionsDir)
    }

    public func installPackage(zipPath: String, force!: Bool = false): InstallResult {
        return installer.install(zipPath, force: force)
    }

    public func uninstallPackage(name: String, force!: Bool = false): InstallResult {
        return uninstaller.uninstall(name, force: force)
    }

    public func listPackages(): ArrayList<InstalledExtInfo> {
        return lister.listPackages()
    }

    public func listInstalled(): ArrayList<InstalledMarkerInfo> {
        return lister.listInstalled()
    }

    public func getPackageInfo(name: String): ?ExtensionManifest {
        match (readManifestFromDir(extensionsDir + "/" + name)) {
            case Some(m) => return Some(m)
            case None => return None
        }
    }

    public func createTemplate(name: String, outputDir!: ?String = None): ?String {
        return installer.createTemplate(name, outputDir: outputDir)
    }
}
