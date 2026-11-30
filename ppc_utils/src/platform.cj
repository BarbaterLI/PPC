package ppc_utils
import std.env.getVariable
import std.process.executeWithOutput
import std.sync.Mutex
import std.fs.{exists, Directory, File}
import ppc_core.runCatching

/*
 * 平台探测与基础文件系统 helper。
 * Cangjie std 无 uname 直接封装，用环境变量 + /proc 存在性判定，
 * 对齐 Python platform.system() 的三态结果。
 */

public enum Platform {
    | Windows | Linux | Macos | Unknown
}

private let platformCache: Platform = detectPlatform()

func detectPlatform(): Platform {
    // Windows 设置 OS=Windows_NT
    if (let Some(os) <- getVariable("OS")) {
        if (os == "Windows_NT") {
            return Platform.Windows
        }
    }
    // Linux 判定：/proc/version 存在
    if (exists("/proc/version")) {
        return Platform.Linux
    }
    // macOS 判定：/System/Library 存在
    if (exists("/System/Library")) {
        return Platform.Macos
    }
    return Platform.Unknown
}

public func currentPlatform(): Platform {
    return platformCache
}

public func isWindows(): Bool {
    match (platformCache) {
        case Platform.Windows => return true
        case _ => return false
    }
}

public func isLinux(): Bool {
    match (platformCache) {
        case Platform.Linux => return true
        case _ => return false
    }
}

public func isMacos(): Bool {
    match (platformCache) {
        case Platform.Macos => return true
        case _ => return false
    }
}

// ---------------------------------------------------------------------------
// 轻量路径 helper（字符串拼接，POSIX 分隔符；Windows 分隔符统一归一化）
// ---------------------------------------------------------------------------

/// 归一化：反斜杠 → 正斜杠，多斜杠折叠，去掉尾部斜杠（根目录除外）
public func normalizePath(p: String): String {
    var s = p.replace("\\", "/")
    while (s.contains("//")) {
        s = s.replace("//", "/")
    }
    if (s.size > 1 && s.endsWith("/")) {
        s = s[0..s.size - 1]
    }
    if (s.isEmpty()) {
        return "."
    }
    return s
}

public func joinPath(base: String, child: String): String {
    let b = normalizePath(base)
    let c = normalizePath(child)
    if (b == "." || b.isEmpty()) {
        return c
    }
    if (c.isEmpty()) {
        return b
    }
    return "${b}/${c}"
}

/// 父目录：/a/b → /a；/a → /；/ → /
public func parentDir(p: String): String {
    let s = normalizePath(p)
    match (s.lastIndexOf('/')) {
        case None => return "."
        case Some(idx) =>
            if (idx == 0) {
                return "/"
            }
            return s[0..idx]
    }
}

/// 末段名：/a/b.mp3 → b.mp3
public func baseName(p: String): String {
    let s = normalizePath(p)
    match (s.lastIndexOf('/')) {
        case None => return s
        case Some(idx) => return s[idx + 1..s.size]
    }
}

public func existsFile(path: String): Bool {
    return exists(path)
}

public func ensureDirectory(path: String): Unit {
    if (!exists(path)) {
        Directory.create(path, recursive: true)
    }
}

/// 当前工作目录（PWD 环境变量优先，读不到时回退 "."）
public func getCurrentDirectory(): String {
    if (let Some(pwd) <- getVariable("PWD")) {
        if (!pwd.isEmpty()) {
            return normalizePath(pwd)
        }
    }
    return "."
}

// ---------------------------------------------------------------------------
// 可执行文件路径（缓存）：Linux 读 /proc/self/exe（readlink 子进程）
// ---------------------------------------------------------------------------

class ExecPathCache {
    private let mtx = Mutex()
    private var cached: ?String = None

    func get(): ?String {
        synchronized (mtx) {
            return cached
        }
    }

    func set(v: String): Unit {
        synchronized (mtx) {
            cached = v
        }
    }
}

let execPathCache = ExecPathCache()

public func getExecutablePath(): String {
    if (let Some(v) <- execPathCache.get()) {
        return v
    }
    var path = ""
    match (currentPlatform()) {
        case Platform.Linux =>
            if (exists("/proc/self/exe")) {
                path = readLinkOnce("/proc/self/exe")
            }
        case Platform.Windows =>
            // 可执行目录由 PPC_ROOT 或 cwd 兜底
            path = ""
        case _ => path = ""
    }
    execPathCache.set(path)
    return path
}

private func readLinkOnce(linkPath: String): String {
    let r = runCatching {
        return executeWithOutput("readlink", ["-f", linkPath])
    }
    match (r) {
        case Ok((code, out, _)) =>
            if (code == 0) {
                return String.fromUtf8(out).trimAscii()
            }
        case _ => ()
    }
    return ""
}
