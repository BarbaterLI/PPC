package ppc_utils
import ppc_core.runCatching
import std.fs.File

/*
 * libc FFI 原语：fsync / open / close / unlink / system。
 * 用于原子落盘的持久化保证与后台任务启动（keep-awake）。
 * CString 为语言内置类型（CPointer<UInt8>），LibC.mallocCString 分配。
 */

foreign {
    func fsync(fd: Int32): Int32
    func open(path: CString, flags: Int32, ...): Int32
    func close(fd: Int32): Int32
    func unlink(path: CString): Int32
    func system(cmd: CString): Int32
}

private const O_RDONLY: Int32 = 0

/// 打开文件（只读）取 fd 并 fsync，保证数据落盘（Linux 允许对 O_RDONLY fd fsync）。
/// 成功返回 0，失败返回 -1。永不抛异常。
func fsyncFileQuietly(path: String): Int32 {
    let r = runCatching {
        let cp = unsafe { LibC.mallocCString(path) }
        var result: Int32 = -1
        try (res = cp.asResource()) {
            let fd = unsafe { open(res.value, O_RDONLY) }
            if (fd >= 0) {
                let rc = unsafe { fsync(fd) }
                unsafe { close(fd) }
                if (rc == 0) {
                    result = 0
                }
            }
        }
        result
    }
    match (r) {
        case Ok(v) => return v
        case _ => return -1
    }
}

/// 删除文件（不抛异常，不存在时静默）。
func deleteFileQuietly(path: String): Unit {
    let r = runCatching {
        let cp = unsafe { LibC.mallocCString(path) }
        try (res = cp.asResource()) {
            unsafe { unlink(res.value) }
        }
        return 0
    }
    match (r) {
        case _ => ()
    }
}

/// 通过 shell 后台执行命令（system + "&"），立即返回。
/// 返回 system() 调用的原始返回值；-1 表示 fork 失败。
func runShellBackground(cmd: String): Int32 {
    let r = runCatching {
        let cp = unsafe { LibC.mallocCString("${cmd} &") }
        return unsafe { system(cp) }
    }
    match (r) {
        case Ok(v) => return v
        case _ => return -1
    }
}

/// 通过 shell 同步执行命令，返回退出状态。
func runShellSync(cmd: String): Int32 {
    let r = runCatching {
        let cp = unsafe { LibC.mallocCString(cmd) }
        return unsafe { system(cp) }
    }
    match (r) {
        case Ok(v) => return v
        case _ => return -1
    }
}

/// 解析十进制整数（无符号、无空白；失败返回 None）。避免依赖扩展接口导入。
public func parseI64(s: String): ?Int64 {
    if (s.isEmpty()) {
        return None
    }
    var v = 0
    for (r in s.toRuneArray()) {
        if (r < r'0' || r > r'9') {
            return None
        }
        v = v * 10 + Int64(UInt32(r) - UInt32(r'0'))
    }
    return Some(v)
}

/// 读小文本文件（UTF-8），失败返回 None。
func readTextFileQuietly(path: String): ?String {
    let r = runCatching {
        let bytes = File.readFrom(path)
        return String.fromUtf8(bytes)
    }
    match (r) {
        case Ok(s) => return Some(s)
        case _ => return None
    }
}
