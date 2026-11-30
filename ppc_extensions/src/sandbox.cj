package ppc_extensions

/*
 * 扩展安全沙箱（M5 / T5.1c）。
 *
 * 对齐 Python: src/extensions/sandbox.py + sandbox_proxies.py。
 *  - PermissionChecker：权限检查 + STRICT/WARN/ALLOW 级别策略
 *  - FilesystemProxy：受限文件操作（路径包含 + 读/写/删审计）
 *  - NetworkProxy：网络访问检查 + executable 主机白名单（通配符）
 *  - SubprocessProxy：受限子进程执行（std.process）
 *  - SandboxContext：门面（executable 类型强制 STRICT + sandbox 子目录）
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.fs.Directory
import std.fs.File
import std.fs.FileInfo
import std.fs.exists
import std.fs.remove
import std.fs.removeIfExists
import std.process.executeWithOutput
import std.fs.Path

// 沙箱权限拒绝异常（对齐 Python PermissionError）
public class SandboxPermissionError <: Exception {
    public init(msg: String) {
        super(msg)
    }
}

// ============================ 路径工具 ============================

// 词法规范化：绝对化（相对路径基于 base）+ 折叠 "." / ".." / 多斜杠。
// （不做符号链接解析——静态词法路径对沙箱包含检查更保守）
func sandboxNormalize(p: String, base: String): String {
    var abs = p
    if (!p.startsWith("/")) {
        abs = base + "/" + p
    }
    let segs = ArrayList<String>()
    for (seg in abs.split("/")) {
        if (seg.isEmpty() || seg == ".") {
            continue
        }
        if (seg == "..") {
            if (segs.size > 0) {
                segs.remove((segs.size - 1)..segs.size)
            }
            continue
        }
        segs.add(seg)
    }
    let sb = StringBuilder()
    for (s in segs) {
        sb.append("/")
        sb.append(s)
    }
    if (sb.toString().isEmpty()) {
        return "/"
    }
    return sb.toString()
}

// 路径包含检查：candidate 是否位于 allowed 之下（含相等）
func pathWithin(candidate: String, allowed: String): Bool {
    if (candidate == allowed) {
        return true
    }
    return candidate.startsWith(allowed + "/")
}

// ============================ 权限检查器 ============================

public class PermissionChecker {
    public let extensionName: String
    private let permissions: ArrayList<ExtensionPermission>
    private let audit: AuditLogger
    public var securityLevel: SecurityLevel
    private let warned = HashMap<String, Bool>()

    public init(extensionName: String, permissions: ArrayList<ExtensionPermission>,
        audit: AuditLogger, securityLevel: SecurityLevel) {
        this.extensionName = extensionName
        this.permissions = permissions
        this.audit = audit
        this.securityLevel = securityLevel
    }

    public func hasPermission(p: ExtensionPermission): Bool {
        for (x in permissions) {
            if (x.code() == p.code()) {
                return true
            }
        }
        return false
    }

    // 检查权限：STRICT 拒绝抛异常；WARN/ALLOW 记审计放行
    public func checkPermission(p: ExtensionPermission, target: String): Bool {
        if (hasPermission(p)) {
            return true
        }
        let permKey = "${p.code()}:${target}"
        audit.logPermissionDenied(extensionName, p.code(), target)
        match (securityLevel) {
            case Allow =>
                if (!warned.contains(permKey)) {
                    warned.add(permKey, true)
                }
                return true
            case Warn =>
                if (!warned.contains(permKey)) {
                    warned.add(permKey, true)
                }
                return true
            case Strict =>
                throw SandboxPermissionError(
                    "Extension '${extensionName}' does not have permission '${p.code()}' to access: ${target}")
        }
    }

    // 资源访问检查（网络/配置）：命中记成功审计；缺失按级别处理
    public func checkResourceAccess(resourceType: String, p: ExtensionPermission,
        target: String, action: String): Bool {
        let isNetwork = resourceType == "network"
        if (hasPermission(p)) {
            if (isNetwork) {
                audit.logNetworkAccess(extensionName, target, method: action, success: true)
            } else {
                audit.logConfigAccess(extensionName, target, operation: action, success: true)
            }
            return true
        }
        if (isNetwork) {
            audit.logNetworkAccess(extensionName, target, method: action, success: false)
        } else {
            audit.logConfigAccess(extensionName, target, operation: action, success: false)
        }
        match (securityLevel) {
            case Allow | Warn =>
                return true
            case Strict =>
                throw SandboxPermissionError(
                    "Extension '${extensionName}' does not have ${p.code()} permission to access: ${target}")
        }
    }

    public func getPermissions(): ArrayList<ExtensionPermission> {
        let out = ArrayList<ExtensionPermission>()
        for (p in permissions) {
            out.add(p)
        }
        return out
    }
}

// ============================ 文件系统代理 ============================

public class FilesystemProxy {
    public let extensionName: String
    private let checker: PermissionChecker
    private let audit: AuditLogger
    public let dataDir: String
    public let allowedPaths: ArrayList<String>

    public init(extensionName: String, checker: PermissionChecker, audit: AuditLogger,
        dataDir: String, allowedPaths: ArrayList<String>) {
        this.extensionName = extensionName
        this.checker = checker
        this.audit = audit
        this.dataDir = dataDir
        this.allowedPaths = allowedPaths
    }

    public func isPathAllowed(path: String): Bool {
        let resolved = sandboxNormalize(path, dataDir)
        for (allowed in allowedPaths) {
            if (pathWithin(resolved, allowed)) {
                return true
            }
        }
        return false
    }

    // 解析为绝对规范路径（相对路径基于数据目录）
    public func resolvePath(path: String): String {
        return sandboxNormalize(path, dataDir)
    }

    public func addAllowedPath(path: String): Unit {
        let resolved = sandboxNormalize(path, "/")
        for (p in allowedPaths) {
            if (p == resolved) {
                return
            }
        }
        allowedPaths.add(resolved)
    }

    // 读文本（权限 + 路径包含 + 审计）
    public func safeReadFile(path: String): String {
        let resolved = resolvePath(path)
        if (!isPathAllowed(resolved)) {
            checker.checkPermission(FilesystemRead, resolved)
            throw SandboxPermissionError(
                "Extension '${extensionName}' cannot access path outside allowed directories: ${resolved}")
        }
        checker.checkPermission(FilesystemRead, resolved)
        let text = String.fromUtf8(File.readFrom(resolved))
        audit.logFileAccess(extensionName, resolved, "read", success: true)
        return text
    }

    public func safeReadBinary(path: String): Array<UInt8> {
        let resolved = resolvePath(path)
        if (!isPathAllowed(resolved)) {
            checker.checkPermission(FilesystemRead, resolved)
            throw SandboxPermissionError(
                "Extension '${extensionName}' cannot access path outside allowed directories: ${resolved}")
        }
        checker.checkPermission(FilesystemRead, resolved)
        let data = File.readFrom(resolved)
        audit.logFileAccess(extensionName, resolved, "read", success: true)
        return data
    }

    func prepareWrite(path: String): String {
        let resolved = resolvePath(path)
        if (!isPathAllowed(resolved)) {
            checker.checkPermission(FilesystemWrite, resolved)
            throw SandboxPermissionError(
                "Extension '${extensionName}' cannot access path outside allowed directories: ${resolved}")
        }
        checker.checkPermission(FilesystemWrite, resolved)
        // 父目录不存在则创建
        match (resolved.lastIndexOf("/")) {
            case Some(i) =>
                if (i > 0) {
                    let parent = resolved[0..i]
                    if (!exists(parent)) {
                        try {
                            Directory.create(parent, recursive: true)
                        } catch (_: Exception) {}
                    }
                }
            case None => ()
        }
        return resolved
    }

    public func safeWriteFile(path: String, content: String): Unit {
        let resolved = prepareWrite(path)
        File.writeTo(resolved, content.toArray())
        audit.logFileAccess(extensionName, resolved, "write", success: true)
    }

    public func safeWriteBinary(path: String, content: Array<UInt8>): Unit {
        let resolved = prepareWrite(path)
        File.writeTo(resolved, content)
        audit.logFileAccess(extensionName, resolved, "write", success: true)
    }

    // 列目录（默认数据目录）
    public func safeListDir(path!: ?String = None): ArrayList<String> {
        let target = match (path) {
            case Some(p) => resolvePath(p)
            case None => dataDir
        }
        if (!isPathAllowed(target)) {
            checker.checkPermission(FilesystemRead, target)
            throw SandboxPermissionError(
                "Extension '${extensionName}' cannot list directory outside allowed paths: ${target}")
        }
        checker.checkPermission(FilesystemRead, target)
        let out = ArrayList<String>()
        for (e in Directory.readFrom(target)) {
            out.add(target + "/" + e.name)
        }
        return out
    }

    public func safeDeleteFile(path: String): Unit {
        let resolved = resolvePath(path)
        if (!isPathAllowed(resolved)) {
            checker.checkPermission(FilesystemDelete, resolved)
            throw SandboxPermissionError(
                "Extension '${extensionName}' cannot delete file outside allowed paths: ${resolved}")
        }
        checker.checkPermission(FilesystemDelete, resolved)
        if (!exists(resolved)) {
            throw SandboxPermissionError("File not found: ${resolved}")
        }
        try {
            removeIfExists(resolved)
            audit.logFileAccess(extensionName, resolved, "delete", success: true)
        } catch (e: Exception) {
            audit.logFileAccess(extensionName, resolved, "delete", success: false)
            throw e
        }
    }
}

// ============================ 网络代理 ============================

public class NetworkProxy {
    public let extensionName: String
    private let checker: PermissionChecker
    private let audit: AuditLogger
    private let packageType: String
    private let allowedHosts: ArrayList<String>

    public init(extensionName: String, checker: PermissionChecker, audit: AuditLogger,
        packageType: String, allowedHosts: ArrayList<String>) {
        this.extensionName = extensionName
        this.checker = checker
        this.audit = audit
        this.packageType = packageType
        this.allowedHosts = allowedHosts
    }

    // 主机白名单（python 类型恒真；executable 按白名单 + 通配符）
    public func isHostAllowed(host: String): Bool {
        if (packageType == "python") {
            return true
        }
        // 剥离端口 + 小写
        var normalized = host
        match (host.indexOf(":")) {
            case Some(i) => normalized = host[0..i]
            case None => ()
        }
        normalized = toLowerAsciiExt(normalized)
        for (pattern in allowedHosts) {
            if (pattern == normalized) {
                return true
            }
            if (pattern.startsWith("*.")) {
                let domain = pattern[2..pattern.size]
                if (normalized == domain || normalized.endsWith("." + domain)) {
                    return true
                }
            }
        }
        return false
    }

    // 主机白名单强校验（executable IPC 网络请求用）
    public func checkNetworkHost(host: String): Unit {
        if (!isHostAllowed(host)) {
            audit.logPermissionDenied(extensionName, "network", host)
            throw SandboxPermissionError(
                "Extension '${extensionName}' cannot access host: ${host}")
        }
    }

    // 网络访问权限检查（STRICT 缺权限抛异常）
    public func checkNetworkAccess(url: String, method!: String = "GET"): Bool {
        return checker.checkResourceAccess("network", Network, url, method)
    }
}

// ============================ 子进程代理 ============================

public class SubprocessResult {
    public let exitCode: Int64
    public let stdout: String
    public let stderr: String
    public init(exitCode: Int64, stdout: String, stderr: String) {
        this.exitCode = exitCode
        this.stdout = stdout
        this.stderr = stderr
    }
}

public class SubprocessProxy {
    public let extensionName: String
    private let checker: PermissionChecker
    private let fs: FilesystemProxy
    private let audit: AuditLogger

    public init(extensionName: String, checker: PermissionChecker, fs: FilesystemProxy,
        audit: AuditLogger) {
        this.extensionName = extensionName
        this.checker = checker
        this.fs = fs
        this.audit = audit
    }

    // 受限子进程执行（列表形式；shell=True 记 critical 审计告警）
    public func safeSubprocess(command: ArrayList<String>, cwd!: ?String = None): SubprocessResult {
        let sb = StringBuilder()
        for (i in 0..command.size) {
            if (i > 0) {
                sb.append(" ")
            }
            sb.append(command[i])
        }
        let cmdStr = sb.toString()
        checker.checkPermission(Subprocess, cmdStr)
        // 工作目录限制：默认扩展数据目录；显式 cwd 必须在允许范围内
        let workDir = match (cwd) {
            case Some(c) =>
                let resolved = fs.resolvePath(c)
                if (!fs.isPathAllowed(resolved)) {
                    throw SandboxPermissionError(
                        "Extension '${extensionName}' cannot run subprocess in disallowed directory: ${c}")
                }
                resolved
            case None => fs.dataDir
        }
        if (command.isEmpty()) {
            throw SandboxPermissionError("empty command")
        }
        let prog = command[0]
        let args = ArrayList<String>()
        for (i in 1..command.size) {
            args.add(command[i])
        }
        try {
            let (code, out, err) = executeWithOutput(prog, args.toArray(),
                workingDirectory: Some(Path(workDir)))
            let result = SubprocessResult(code, String.fromUtf8(out), String.fromUtf8(err))
            audit.logSubprocess(extensionName, cmdStr, success: code == 0)
            return result
        } catch (e: SandboxPermissionError) {
            throw e
        } catch (e: Exception) {
            audit.logSubprocess(extensionName, cmdStr, success: false)
            throw e
        }
    }
}

// ============================ 沙箱门面 ============================

public class SandboxConfig {
    public let extensionName: String
    public let permissions: ArrayList<ExtensionPermission>
    public let audit: AuditLogger
    public var securityLevel: SecurityLevel
    public let dataDirOpt: ?String
    public let allowedPaths: ArrayList<String>
    public let packageType: String
    public let allowedHosts: ArrayList<String>

    public init(extensionName: String, permissions: ArrayList<ExtensionPermission>,
        audit: AuditLogger, securityLevel!: SecurityLevel = Strict,
        dataDir!: ?String = None, allowedPaths!: ArrayList<String> = ArrayList<String>(),
        packageType!: String = "python", allowedHosts!: ArrayList<String> = ArrayList<String>()) {
        this.extensionName = extensionName
        this.permissions = permissions
        this.audit = audit
        this.securityLevel = securityLevel
        this.dataDirOpt = dataDir
        this.allowedPaths = allowedPaths
        this.packageType = packageType
        this.allowedHosts = allowedHosts
    }
}

// 沙箱门面：实现 base.cj 的 SandboxLike 接口（扩展配置读写经由沙箱）
public class SandboxContext <: SandboxLike {
    public let extensionName: String
    public var securityLevel: SecurityLevel
    public let dataDir: String
    public let checker: PermissionChecker
    public let filesystem: FilesystemProxy
    public let network: NetworkProxy
    public let subprocess: SubprocessProxy

    public init(config: SandboxConfig) {
        this.extensionName = config.extensionName
        var level = config.securityLevel
        let dir = match (config.dataDirOpt) {
            case Some(d) => d
            case None => defaultDataDir() + "/" + config.extensionName
        }
        this.dataDir = dir
        ensureDir(dir)
        var allowed = ArrayList<String>()
        allowed.add(sandboxNormalize(dir, "/"))

        // executable 类型强化：强制 STRICT + 仅 sandbox/ 子目录
        if (config.packageType == "executable") {
            level = Strict
            let sandboxDir = dir + "/sandbox"
            ensureDir(sandboxDir)
            allowed = ArrayList<String>()
            allowed.add(sandboxNormalize(sandboxDir, "/"))
        } else {
            for (p in config.allowedPaths) {
                let resolved = sandboxNormalize(p, "/")
                var dup = false
                for (a in allowed) {
                    if (a == resolved) {
                        dup = true
                        break
                    }
                }
                if (!dup) {
                    allowed.add(resolved)
                }
            }
        }
        this.securityLevel = level
        this.checker = PermissionChecker(config.extensionName, config.permissions,
            config.audit, level)
        this.filesystem = FilesystemProxy(config.extensionName, checker, config.audit,
            dataDir, allowed)
        this.network = NetworkProxy(config.extensionName, checker, config.audit,
            config.packageType, config.allowedHosts)
        this.subprocess = SubprocessProxy(config.extensionName, checker, filesystem,
            config.audit)
    }

    public func hasNetworkPermission(): Bool {
        return checker.hasPermission(Network)
    }

    public func hasSubprocessPermission(): Bool {
        return checker.hasPermission(Subprocess)
    }

    // ---- SandboxLike 接口实现 ----
    public func hasPermission(p: ExtensionPermission): Bool {
        return checker.hasPermission(p)
    }

    public func safeReadFile(path: String): String {
        return filesystem.safeReadFile(path)
    }

    public func safeWriteFile(path: String, content: String): Unit {
        filesystem.safeWriteFile(path, content)
    }

    public func safeDeleteFile(path: String): Unit {
        filesystem.safeDeleteFile(path)
    }

    public func checkNetworkAccess(url: String, method!: String = "GET"): Bool {
        return network.checkNetworkAccess(url, method: method)
    }

    public func isHostAllowed(host: String): Bool {
        return network.isHostAllowed(host)
    }

    public func checkNetworkHost(host: String): Unit {
        network.checkNetworkHost(host)
    }

    public func getPermissions(): ArrayList<ExtensionPermission> {
        return checker.getPermissions()
    }

    public func addAllowedPath(path: String): Unit {
        filesystem.addAllowedPath(path)
    }
}
