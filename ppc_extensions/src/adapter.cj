package ppc_extensions

/*
 * executable 适配层（M5 / T5.2）。
 *
 * 对齐 Python: src/extensions/{process_manager,resource_monitor,
 * executable_adapter,ipc_bridge}.py。
 *  - ExecutableProcessManager：exe 解析 + SHA-256 校验 + spawn + 存活验证
 *    （.exe 入口仅 Windows；Linux 下允许脚本/ELF 入口 —— fallback 原则，
 *    便于跨平台联调与测试）
 *  - ResourceMonitor：/proc 轮询 CPU 时间/内存 RSS/运行超时，超限终止
 *  - ExecutableExtensionAdapter：子进程包装为 Extension（IPC 转发 / stub 回退）
 *  - IPCRequestHandler：exe 反向请求（网络主机白名单校验）
 */

import std.collection.ArrayList
import std.fs.File
import std.fs.exists
import std.process.Process
import std.process.ProcessRedirect
import std.process.SubProcess
import std.process.findProcess
import std.process.launch
import std.sync.ReentrantMutex
import stdx.encoding.json.JsonValue
import ppc_zip.sha256Hex
import ppc_utils.isWindows

// executable 扩展加载错误
public class ExecutableExtensionError <: Exception {
    public init(msg: String) {
        super(msg)
    }
}

// 可执行扩展已被判定为不健康（资源超限 / IPC 丢失）
public class ExtensionUnhealthyError <: Exception {
    public init(msg: String) {
        super(msg)
    }
}

// ============================ 进程管理 ============================

public class ExecutableProcessManager {
    // .exe 入口仅 Windows；其他入口（脚本/ELF）跨平台可用
    public func supportedPlatform(entryPoint: String): Bool {
        if (entryPoint.endsWith(".exe")) {
            return isWindows()
        }
        return true
    }

    // 解析 exe 路径并校验存在
    public func resolveExePath(packagePath: String, manifest: ExtensionManifest): String {
        if (manifest.entryPoint.isEmpty()) {
            throw ExecutableExtensionError(
                "Executable extension '${manifest.name}' missing entry_point (expected executable filename)")
        }
        let exePath = packagePath + "/" + manifest.entryPoint
        if (!exists(exePath)) {
            throw ExecutableExtensionError(
                "Executable extension '${manifest.name}': file not found: ${exePath}")
        }
        return exePath
    }

    // SHA-256 完整性校验（manifest.sha256 为空时跳过并记审计告警）
    public func verifySha256(exePath: String, manifest: ExtensionManifest,
        audit!: ?AuditLogger = None): Unit {
        if (manifest.sha256.isEmpty()) {
            match (audit) {
                case Some(a) => a.logEvent(manifest.name, "SHA256_SKIP",
                    manifest.name, "warn")
                case None => ()
            }
            return
        }
        let actual: String
        try {
            actual = sha256Hex(File.readFrom(exePath))
        } catch (e: Exception) {
            throw ExecutableExtensionError(
                "Executable extension '${manifest.name}' failed to read exe for hash verification: ${e.message}")
        }
        if (toLowerAsciiExt(actual) != toLowerAsciiExt(manifest.sha256)) {
            throw ExecutableExtensionError(
                "Executable hash mismatch for '${manifest.name}': expected ${manifest.sha256}, got ${actual}")
        }
    }

    // 启动进程（stdio 继承；长驻进程）
    public func spawnProcess(exePath: String, name: String): SubProcess {
        try {
            return launch(exePath, [])
        } catch (e: Exception) {
            throw ExecutableExtensionError(
                "Executable extension '${name}' failed to spawn: ${e.message}")
        }
    }

    // 等待启动并验证仍在运行（wait 探测避免僵尸误判）
    public func verifyAlive(process: SubProcess, name: String): Unit {
        sleepExt(100)
        if (procExited(process)) {
            throw ExecutableExtensionError(
                "Executable extension '${name}' process exited immediately")
        }
    }

    // 终止进程（先优雅后强制；保证实际退出）
    public func terminate(process: SubProcess, name: String): Unit {
        try {
            if (process.isAlive()) {
                let p = findProcess(process.pid)
                p.terminate() // 优雅
                try {
                    process.wait(timeout: Some(Duration.second * 5))
                } catch (_: Exception) {
                    p.terminate(force: true) // 升级 kill
                    try {
                        process.wait(timeout: Some(Duration.second * 5))
                    } catch (_: Exception) {}
                }
            }
        } catch (_: Exception) {}
    }
}

func sleepExt(ms: Int64): Unit {
    sleep(Duration.millisecond * ms)
}

// 进程是否已退出（wait 探测；僵尸进程视为已退出并顺手回收）
func procExited(process: SubProcess): Bool {
    try {
        let _ = process.wait(timeout: Some(Duration.millisecond))
        return true
    } catch (_: Exception) {
        return false // 超时 → 仍在运行
    }
}

// ============================ 资源监控 ============================

public struct ResourceUsage {
    public let cpuJiffies: Int64
    public let rssKb: Int64
    public let elapsedMs: Int64

    public init(cpuJiffies: Int64, rssKb: Int64, elapsedMs: Int64) {
        this.cpuJiffies = cpuJiffies
        this.rssKb = rssKb
        this.elapsedMs = elapsedMs
    }
}

// 读取 /proc/<pid>/stat 与 status（Linux；失败返回 None）
public func readProcUsage(pid: Int64, startMs: Int64): ?ResourceUsage {
    try {
        let stat = String.fromUtf8(File.readFrom("/proc/${pid}/stat"))
        // stat: pid (comm) state ppid ... utime=14 stime=15（括号后从 state 起数）
        let closeIdx = stat.indexOf(")") ?? 0
        let after = stat[(closeIdx + 1)..stat.size].trimAscii()
        let fields = after.split(" ")
        // fields[0]=state ... fields[11]=utime fields[12]=stime
        if (fields.size < 13) {
            return None
        }
        let utime = parseProcNum(fields[11]) ?? 0
        let stime = parseProcNum(fields[12]) ?? 0
        var rssKb: Int64 = 0
        try {
            let status = String.fromUtf8(File.readFrom("/proc/${pid}/status"))
            for (ln in status.split("\n")) {
                if (ln.startsWith("VmRSS:")) {
                    let parts = ln.split(":")[1].trimAscii().split(" ")
                    if (parts.size > 0) {
                        rssKb = parseProcNum(parts[0]) ?? 0
                    }
                    break
                }
            }
        } catch (_: Exception) {}
        let now = nowMsExt()
        return Some(ResourceUsage(utime + stime, rssKb, now - startMs))
    } catch (_: Exception) {
        return None
    }
}

func parseProcNum(s: String): ?Int64 {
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

// 资源限制（从 manifest.resource_limits 解析）
public struct ResourceLimits {
    public var maxCpuJiffies: ?Int64 = None // 累计 CPU 时间（jiffies ≈ 10ms）
    public var maxMemoryMb: ?Int64 = None
    public var timeoutMs: ?Int64 = None

    public init() {}

    public static func fromManifest(limits: ArrayList<(String, ExtConfigValue)>): ResourceLimits {
        var out = ResourceLimits()
        for ((k, v) in limits) {
            match (k) {
                case "max_cpu_percent" =>
                    // 百分比语义在无采样窗口下近似为 CPU 时间上限（秒*100）
                    match (v) {
                        case ECInt(n) => out.maxCpuJiffies = Some(n * 100)
                        case ECStr(s) => out.maxCpuJiffies = parseProcNum(s)
                        case _ => ()
                    }
                case "max_memory_mb" =>
                    match (v) {
                        case ECInt(n) => out.maxMemoryMb = Some(n)
                        case ECStr(s) => out.maxMemoryMb = parseProcNum(s)
                        case _ => ()
                    }
                case "timeout_seconds" =>
                    match (v) {
                        case ECInt(n) => out.timeoutMs = Some(n * 1000)
                        case ECStr(s) =>
                            match (parseProcNum(s)) {
                                case Some(sec) => out.timeoutMs = Some(sec * 1000)
                                case None => ()
                            }
                        case _ => ()
                    }
                case _ => ()
            }
        }
        return out
    }
}

// 单次资源检查：超限返回原因字符串，正常返回 None
public func checkResourceOnce(pid: Int64, startMs: Int64, limits: ResourceLimits): ?String {
    if (!limits.maxCpuJiffies.isSome() && !limits.maxMemoryMb.isSome() && !limits.timeoutMs.isSome()) {
        return None
    }
    match (readProcUsage(pid, startMs)) {
        case None => return None // 进程退出或 /proc 不可用
        case Some(u) =>
            match (limits.timeoutMs) {
                case Some(t) =>
                    if (u.elapsedMs > t) {
                        return Some("timeout: ${u.elapsedMs}ms > ${t}ms")
                    }
                case None => ()
            }
            match (limits.maxMemoryMb) {
                case Some(m) =>
                    if (u.rssKb > m * 1024) {
                        return Some("memory: ${u.rssKb}KB > ${m}MB")
                    }
                case None => ()
            }
            match (limits.maxCpuJiffies) {
                case Some(c) =>
                    if (u.cpuJiffies > c) {
                        return Some("cpu: ${u.cpuJiffies}jiffies > ${c}")
                    }
                case None => ()
            }
            return None
    }
}

// 资源监控循环（守护线程入口；超限终止进程并标记适配器失败）
public class ResourceMonitor {
    private let pm = ExecutableProcessManager()

    public func monitor(process: SubProcess, manifest: ExtensionManifest,
        adapter: ExecutableExtensionAdapter, pollIntervalMs!: Int64 = 500): Unit {
        let limits = ResourceLimits.fromManifest(manifest.resourceLimits)
        let startMs = nowMsExt()
        if (!limits.maxCpuJiffies.isSome() && !limits.maxMemoryMb.isSome() && !limits.timeoutMs.isSome()) {
            return
        }
        while (!procExited(process)) {
            match (checkResourceOnce(process.pid, startMs, limits)) {
                case Some(reason) =>
                    pm.terminate(process, manifest.name)
                    adapter.markFailed("resource limit exceeded: ${reason}")
                    return
                case None => ()
            }
            sleepExt(pollIntervalMs)
        }
    }
}

// ============================ IPC 反向请求桥 ============================

public class IPCRequestHandler {
    // 处理来自可执行扩展的反向请求（返回 JSON 字符串；白名单拒绝抛异常）
    public func handle(extName: String, sandboxContext: SandboxContext,
        action: String, data: ArrayList<(String, String)>): String {
        // 网络相关请求：校验主机白名单
        if (action == "network_request" || action == "check_network_host" || action == "http_request") {
            var host = ""
            match (dataFind(data, "host")) {
                case Some(h) => host = h
                case None =>
                    match (dataFind(data, "url")) {
                        case Some(u) => host = u
                        case None => ()
                    }
            }
            if (!host.isEmpty()) {
                sandboxContext.checkNetworkHost(host)
            }
            return "{\"allowed\":true,\"host\":\"${auditJsonEscape(host)}\"}"
        }
        if (action == "health_check") {
            return "{\"status\":\"ok\"}"
        }
        return "{\"action\":\"${auditJsonEscape(action)}\",\"handled\":false,\"error\":\"unknown_action\"}"
    }
}

func dataFind(data: ArrayList<(String, String)>, key: String): ?String {
    for ((k, v) in data) {
        if (k == key) {
            return Some(v)
        }
    }
    return None
}

// ============================ 可执行扩展适配器 ============================

public class ExecutableExtensionAdapter <: Extension {
    private let pm = ExecutableProcessManager()
    public let process: SubProcess
    public let sandbox: SandboxContext
    public let audit: AuditLogger
    public let ipcClient: ?IPCClient
    public let ipcServer: ?IPCServer
    private var failedFlag = false
    private let failLock = ReentrantMutex()

    public init(manifest: ExtensionManifest, process: SubProcess, sandbox: SandboxContext,
        audit: AuditLogger, ipcClient!: ?IPCClient = None, ipcServer!: ?IPCServer = None) {
        super(manifest.toMetadata())
        this.process = process
        this.sandbox = sandbox
        this.audit = audit
        this.ipcClient = ipcClient
        this.ipcServer = ipcServer
    }

    public func isFailed(): Bool {
        synchronized (failLock) {
            return failedFlag
        }
    }

    public func markFailed(reason: String): Unit {
        synchronized (failLock) {
            failedFlag = true
        }
        audit.logEvent(metadata.name, "EXTENSION_UNHEALTHY", metadata.name, "error")
    }

    // 请求数据摘要（避免记录完整 payload）
    static func summarizeData(data: ArrayList<(String, String)>): String {
        if (data.isEmpty()) {
            return ""
        }
        let sb = StringBuilder()
        var first = true
        for ((k, _) in data) {
            if (!first) {
                sb.append(",")
            }
            first = false
            sb.append("${k}:str")
        }
        return sb.toString()
    }

    func sendIpc(action: String, data: ArrayList<(String, String)>): ?IPCResponse {
        match (ipcClient) {
            case None =>
                // stub 模式（未配置 IPC）：记录审计并返回 None
                audit.logIpcCall(metadata.name, action, summarizeData(data), "stub")
                return None
            case Some(client) =>
                try {
                    let resp = client.call(action, data: data)
                    audit.logIpcCall(metadata.name, action, summarizeData(data),
                        if (resp.isOk()) { "ok" } else { "error" })
                    return Some(resp)
                } catch (e: Exception) {
                    markFailed("IPC connection lost: ${e.message}")
                    audit.logIpcCall(metadata.name, action, summarizeData(data), "error")
                    return None
                }
        }
    }

    // ---- Extension 生命周期 ----

    public func initialize(): Unit {
        match (sendIpc("initialize", ArrayList<(String, String)>())) {
            case Some(resp) =>
                if (!resp.isOk()) {
                    audit.logEvent(metadata.name, "EXTENSION_INIT", metadata.name, "error")
                }
            case None => ()
        }
        this.initialized = true
    }

    public func cleanup(): Unit {
        // 先停 IPC 服务端，再停进程
        match (ipcServer) {
            case Some(srv) => srv.stop()
            case None => ()
        }
        match (ipcClient) {
            case Some(c) => c.close()
            case None => ()
        }
        pm.terminate(process, metadata.name)
        this.initialized = false
    }

    // 健康检查：进程存活 + 未失败
    public func healthCheck(): Bool {
        if (isFailed()) {
            return false
        }
        if (procExited(process)) {
            markFailed("process exited")
            return false
        }
        match (sendIpc("health_check", ArrayList<(String, String)>())) {
            case Some(resp) => return resp.isOk()
            case None => return true // stub 模式：进程活着即健康
        }
    }

    // 处理调用（IPC 转发；未配置 IPC 时 stub）
    public func processCall(data: ArrayList<(String, String)>): ?String {
        if (isFailed()) {
            throw ExtensionUnhealthyError("extension '${metadata.name}' is unhealthy")
        }
        match (sendIpc("process", data)) {
            case Some(resp) =>
                if (resp.isOk()) {
                    return Some(resp.result)
                }
                return None
            case None => return None
        }
    }
}
