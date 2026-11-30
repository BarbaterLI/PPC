package ppc_extensions

/*
 * 扩展安全审计日志（M5 / T5.1a）。
 *
 * 对齐 Python: src/extensions/security.py。
 *  - AuditAction / AuditResult 枚举
 *  - AuditEntry：结构化条目（JSON 行格式写入 logs/extension_audit.log）
 *  - AuditLogger：文件访问/网络/子进程/配置/权限拒绝/IPC/通用事件审计
 *
 * 线程安全：文件追加由 monitor 锁保护（对齐 Python threading.Lock）。
 */

import std.collection.ArrayList
import std.fs.Directory
import std.fs.File
import std.fs.exists
import std.sync.ReentrantMutex
import std.time.DateTime

public enum AuditAction {
    | FileRead
    | FileWrite
    | FileDelete
    | FileList
    | NetworkAccess
    | SubprocessExec
    | ConfigRead
    | ConfigWrite
    | PermissionDenied
    | IpcCall

    public func code(): String {
        match (this) {
            case FileRead => "file_read"
            case FileWrite => "file_write"
            case FileDelete => "file_delete"
            case FileList => "file_list"
            case NetworkAccess => "network_access"
            case SubprocessExec => "subprocess_exec"
            case ConfigRead => "config_read"
            case ConfigWrite => "config_write"
            case PermissionDenied => "permission_denied"
            case IpcCall => "ipc_call"
        }
    }
}

public enum AuditResult {
    | Success
    | Denied
    | Error
    | Warn

    public func code(): String {
        match (this) {
            case Success => "success"
            case Denied => "denied"
            case Error => "error"
            case Warn => "warn"
        }
    }
}

func auditJsonEscape(s: String): String {
    // 逐字节处理：控制字符转义，其余（含多字节 UTF-8）原样透传
    let bytes = s.toArray()
    let out = ArrayList<Byte>()
    for (i in 0..bytes.size) {
        let b = bytes[i]
        if (b == 0x22) {
            out.add(0x5C)
            out.add(0x22)
        } else if (b == 0x5C) {
            out.add(0x5C)
            out.add(0x5C)
        } else if (b == 0x0A) {
            out.add(0x5C)
            out.add(0x6E)
        } else if (b == 0x0D) {
            out.add(0x5C)
            out.add(0x72)
        } else if (b == 0x09) {
            out.add(0x5C)
            out.add(0x74)
        } else if (b < 0x20) {
            let hi = (b >> 4) & 0xF
            let lo = b & 0xF
            let hexDigits = "0123456789abcdef".toArray()
            out.add(0x5C)
            out.add(0x75) // 'u'
            out.add(hexDigits[Int64(hi)])
            out.add(hexDigits[Int64(lo)])
        } else {
            out.add(b)
        }
    }
    let arr = Array<Byte>(out.size, { _: Int64 => 0u8 })
    for (i in 0..out.size) {
        arr[i] = out[i]
    }
    return String.fromUtf8(arr)
}

public class AuditEntry {
    public let timestamp: String
    public let extensionName: String
    public let action: String
    public let target: String
    public let result: String
    public let details: ArrayList<(String, String)>

    public init(timestamp: String, extensionName: String, action: String, target: String,
        result: String, details!: ArrayList<(String, String)> = ArrayList<(String, String)>()) {
        this.timestamp = timestamp
        this.extensionName = extensionName
        this.action = action
        this.target = target
        this.result = result
        this.details = details
    }

    public func toJson(): String {
        let sb = StringBuilder()
        sb.append("{\"timestamp\":\"${auditJsonEscape(timestamp)}\"")
        sb.append(",\"extension_name\":\"${auditJsonEscape(extensionName)}\"")
        sb.append(",\"action\":\"${auditJsonEscape(action)}\"")
        sb.append(",\"target\":\"${auditJsonEscape(target)}\"")
        sb.append(",\"result\":\"${auditJsonEscape(result)}\"")
        sb.append(",\"details\":{")
        var first = true
        for ((k, v) in details) {
            if (!first) {
                sb.append(",")
            }
            first = false
            sb.append("\"${auditJsonEscape(k)}\":\"${auditJsonEscape(v)}\"")
        }
        sb.append("}}")
        return sb.toString()
    }
}

public class AuditLogger {
    private let logDir: String
    private let lock = ReentrantMutex()
    public let logFile: String

    public init(logDir!: ?String = None) {
        match (logDir) {
            case Some(d) => this.logDir = d
            case None => this.logDir = defaultLogDir()
        }
        if (!exists(this.logDir)) {
            try {
                Directory.create(this.logDir, recursive: true)
            } catch (_: Exception) {}
        }
        this.logFile = this.logDir + "/extension_audit.log"
    }

    func log(extensionName: String, action: String, target: String, result: String,
        details!: ArrayList<(String, String)> = ArrayList<(String, String)>()): Unit {
        let entry = AuditEntry(nowIso(), extensionName, action, target, result, details: details)
        let line = entry.toJson() + "\n"
        synchronized (lock) {
            try {
                // 读旧追加新（审计日志量小；避免依赖不确定的 append 打开模式）
                var old = ""
                if (exists(logFile)) {
                    old = String.fromUtf8(File.readFrom(logFile))
                }
                File.writeTo(logFile, (old + line).toArray())
            } catch (_: Exception) {
                // 写失败静默（对齐 Python error 日志）
            }
        }
    }

    public func logFileAccess(extensionName: String, path: String, operation: String,
        success!: Bool = true, details!: ArrayList<(String, String)> = ArrayList<(String, String)>()): Unit {
        var action = AuditAction.FileRead
        if (operation == "write") {
            action = AuditAction.FileWrite
        } else if (operation == "delete") {
            action = AuditAction.FileDelete
        } else if (operation == "list") {
            action = AuditAction.FileList
        }
        var result = AuditResult.Success
        if (!success) {
            result = AuditResult.Denied
        }
        log(extensionName, action.code(), path, result.code(), details: details)
    }

    public func logNetworkAccess(extensionName: String, url: String, method!: String = "GET",
        success!: Bool = true, details!: ArrayList<(String, String)> = ArrayList<(String, String)>()): Unit {
        var d = ArrayList<(String, String)>()
        for ((k, v) in details) {
            d.add((k, v))
        }
        d.add(("method", method))
        var result = AuditResult.Success
        if (!success) {
            result = AuditResult.Denied
        }
        log(extensionName, AuditAction.NetworkAccess.code(), url, result.code(), details: d)
    }

    public func logSubprocess(extensionName: String, command: String,
        success!: Bool = true, details!: ArrayList<(String, String)> = ArrayList<(String, String)>()): Unit {
        var result = AuditResult.Success
        if (!success) {
            result = AuditResult.Denied
        }
        log(extensionName, AuditAction.SubprocessExec.code(), command, result.code(), details: details)
    }

    public func logConfigAccess(extensionName: String, key: String, operation!: String = "read",
        success!: Bool = true, details!: ArrayList<(String, String)> = ArrayList<(String, String)>()): Unit {
        var action = AuditAction.ConfigRead
        if (operation == "write") {
            action = AuditAction.ConfigWrite
        }
        var result = AuditResult.Success
        if (!success) {
            result = AuditResult.Denied
        }
        log(extensionName, action.code(), key, result.code(), details: details)
    }

    public func logPermissionDenied(extensionName: String, permission: String, target: String,
        details!: ArrayList<(String, String)> = ArrayList<(String, String)>()): Unit {
        var d = ArrayList<(String, String)>()
        for ((k, v) in details) {
            d.add((k, v))
        }
        d.add(("permission", permission))
        log(extensionName, AuditAction.PermissionDenied.code(), target, AuditResult.Denied.code(), details: d)
    }

    public func logIpcCall(extensionName: String, action: String, dataSummary: String,
        responseStatus: String, details!: ArrayList<(String, String)> = ArrayList<(String, String)>()): Unit {
        var d = ArrayList<(String, String)>()
        for ((k, v) in details) {
            d.add((k, v))
        }
        d.add(("data_summary", dataSummary))
        log(extensionName, AuditAction.IpcCall.code(), action, responseStatus, details: d)
    }

    // 通用扩展事件（生命周期：加载/启用/禁用/卸载等）
    public func logEvent(extensionName: String, action: String, target: String, result: String,
        details!: ArrayList<(String, String)> = ArrayList<(String, String)>()): Unit {
        log(extensionName, action, target, result, details: details)
    }

    public func getLogFilePath(): String {
        return logFile
    }

    // 读取最近 limit 条审计日志（从新到旧）
    public func readRecentLogs(limit!: Int64 = 100): ArrayList<String> {
        let entries = ArrayList<String>()
        synchronized (lock) {
            if (!exists(logFile)) {
                return entries
            }
            try {
                let text = String.fromUtf8(File.readFrom(logFile))
                let lines = text.split("\n")
                var valid = ArrayList<String>()
                for (l in lines) {
                    if (!l.isEmpty()) {
                        valid.add(l)
                    }
                }
                var start = valid.size - limit
                if (start < 0) {
                    start = 0
                }
                var i = valid.size - 1
                while (i >= start) {
                    entries.add(valid[i])
                    i -= 1
                }
            } catch (_: Exception) {}
        }
        return entries
    }
}

// UTC ISO-8601 时间戳（对齐 Python datetime.now(UTC).isoformat()）
func nowIso(): String {
    let ms = DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()
    let secs = ms / 1000
    let millis = ms % 1000
    // Unix epoch → civil date（Howard Hinnant 算法）
    let days = secs / 86400
    let rem = secs % 86400
    let hh = rem / 3600
    let mm = (rem % 3600) / 60
    let ss = rem % 60
    let z = days + 719468
    let era = z / 146097
    let doe = z - era * 146097
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365
    let y = yoe + era * 400
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100)
    let mp = (5 * doy + 2) / 153
    let d = doy - (153 * mp + 2) / 5 + 1
    var m = mp + 3
    if (mp >= 10) {
        m = mp - 9
    }
    var yy = y
    if (m <= 2) {
        yy = y + 1
    }
    func pad2(n: Int64): String {
        if (n < 10) {
            return "0${n}"
        }
        return "${n}"
    }
    func pad3(n: Int64): String {
        if (n < 10) {
            return "00${n}"
        }
        if (n < 100) {
            return "0${n}"
        }
        return "${n}"
    }
    return "${yy}-${pad2(m)}-${pad2(d)}T${pad2(hh)}:${pad2(mm)}:${pad2(ss)}.${pad3(millis)}Z"
}
