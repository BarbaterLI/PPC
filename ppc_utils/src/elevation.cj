package ppc_utils
import std.collection.ArrayList
import std.process.executeWithOutput
import ppc_core.runCatching

/*
 * 权限提升工具 —— 对齐 Python src/utils/elevation.py
 *
 * Windows UAC 分支在仓颉 Linux 一级目标上为桩（isWindows 时返回 false）。
 * POSIX 行为对齐：检测权限错误（errno EACCES / EPERM），打印 sudo 提示，
 * handlePermissionErrorOrElevate 返回 false 让调用方按普通错误处理
 * （Python 版在非 Windows 上同样不自动重启进程）。
 */

public const EACCES = 13
public const EPERM = 1

/// 判断异常是否为权限错误（消息中含 "Permission denied" / "denied" / errno 提示）
public func isPermissionError(e: Exception): Bool {
    let msg = e.message.toAsciiLower()
    return msg.contains("permission denied") || msg.contains("access denied") ||
        msg.contains("denied") || msg.contains("权限")
}

/// 当前进程是否已具备管理员/root 权限（POSIX: euid == 0）
public func isElevated(): Bool {
    match (currentPlatform()) {
        case Platform.Linux | Platform.Macos =>
            let r = runCatching {
                return executeWithOutput("id", ["-u"])
            }
            match (r) {
                case Ok((code, out, _)) =>
                    if (code == 0) {
                        return String.fromUtf8(out).trimAscii() == "0"
                    }
                case _ => ()
            }
            return false
        case _ => return false
    }
}

/// 遇到权限错误时打印友好提示并尝试提权。
/// Linux/macOS：仅打印 sudo 建议并返回 false（不自动重启，对齐 Python 非 Windows 行为）。
/// Windows：桩，返回 false。
public func handlePermissionErrorOrElevate(e: Exception): Bool {
    if (!isPermissionError(e)) {
        return false
    }
    if (isElevated()) {
        // 已是 root 仍报权限错误（文件被占用 / ACL）→ 不再尝试提权
        return false
    }
    printPermissionHint(e)
    return false
}

/// 打印权限问题提示（无 ANSI 依赖的纯文本版；CLI 场景由上层用彩色面板复写）
func printPermissionHint(e: Exception): Unit {
    let cmd = buildCommandHint()
    println("")
    println("============================================================")
    println("[ppc] 保存文件时遇到权限问题 / Permission denied")
    println("  错误: ${e.message}")
    println("")
    if (isWindows()) {
        println("请以管理员身份重新运行:")
        println("  ${cmd}")
    } else {
        println("请使用 sudo 重新运行:")
        println("  sudo ${cmd}")
    }
    println("============================================================")
}

/// 构造重运行命令提示（PPC_ROOT + 可执行名 + 环境占位）
func buildCommandHint(): String {
    let exe = getExecutablePath()
    let name = if (exe.isEmpty()) { "ppc" } else { baseName(exe) }
    return name
}
