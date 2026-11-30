package ppc_utils
import std.env.getVariable
import std.process.executeWithOutput
import std.sync.Mutex
import ppc_core.runCatching

/*
 * 跨平台防休眠 —— 对齐 Python src/utils/keep_awake.py
 *
 * Linux 策略（与 Python 一致的优先级）：
 *   1. xdg-screensaver suspend（X11 会话）
 *   2. xset DPMS 关闭
 *   3. systemd-inhibit 常驻兜底（headless）—— 通过 nohup 后台启动并记录 PID，
 *      释放时 kill 该 PID（仓颉 std.process 无非等待式 Popen，改用 PID 文件方案）
 * macOS：caffeinate -d -i -t 86400
 * Windows：仓颉 x86_64-windows-gnu 目标暂不发布，桩实现返回 false
 */

public class ScreenKeepAwake {
    private let mtx = Mutex()
    private var isActiveFlag = false
    private var inhibitPid: Int64 = 0
    private var inhibitPidFile = ""

    public init() {}

    /// 启用防休眠。返回是否成功。
    public func keepAwake(): Bool {
        synchronized (mtx) {
            if (isActiveFlag) {
                return true
            }
            var ok = false
            match (currentPlatform()) {
                case Platform.Linux => ok = keepAwakeLinux()
                case Platform.Macos => ok = keepAwakeMacos()
                case _ => ok = false
            }
            if (ok) {
                isActiveFlag = true
            }
            return ok
        }
    }

    /// 释放防休眠。
    public func allowSleep(): Unit {
        synchronized (mtx) {
            if (!isActiveFlag) {
                return
            }
            match (currentPlatform()) {
                case Platform.Linux => allowSleepLinux()
                case Platform.Macos => allowSleepMacos()
                case _ => ()
            }
            isActiveFlag = false
        }
    }

    public func isActive(): Bool {
        synchronized (mtx) {
            return isActiveFlag
        }
    }

    // ------------------------------------------------------------------
    // Linux
    // ------------------------------------------------------------------

    private func keepAwakeLinux(): Bool {
        // 1. xdg-screensaver（X11）
        let xdg = runCatching {
            return executeWithOutput("xdg-screensaver", ["suspend"])
        }
        match (xdg) {
            case Ok((code, _, _)) =>
                if (code == 0) {
                    return true
                }
            case _ => ()
        }
        // 2. xset DPMS
        let xset = runCatching {
            return executeWithOutput("xset", ["s", "off", "dpms", "0", "0", "0"])
        }
        match (xset) {
            case Ok((code, _, _)) =>
                if (code == 0) {
                    return true
                }
            case _ => ()
        }
        // 3. systemd-inhibit 常驻兜底：nohup 后台 + PID 文件
        let tmpDir = if (let Some(t) <- getVariable("TMPDIR")) { t } else { "/tmp" }
        let pidFile = normalizePath("${tmpDir}/ppc-keepawake-${readSelfPid()}.pid")
        inhibitPidFile = pidFile
        let cmd = "nohup systemd-inhibit --what=idle:sleep --why='PPC_NEXT 长任务进行中'" +
            " --mode=block sleep 2147483647 >/dev/null 2>&1 & echo $! > '${pidFile}'"
        let rc = runShellBackground2(cmd)
        if (rc != 0) {
            return false
        }
        // 读回 PID 验证启动成功
        if (let Some(content) <- readTextFileQuietly(pidFile)) {
            match (parseI64(content.trimAscii())) {
                case Some(pid) =>
                    inhibitPid = pid
                    // 验证进程存活
                    let alive = runCatching {
                        return executeWithOutput("kill", ["-0", pid.toString()])
                    }
                    match (alive) {
                        case Ok((code, _, _)) =>
                            if (code == 0) {
                                return true
                            }
                        case _ => ()
                    }
                case None => ()
            }
        }
        return false
    }

    /// system(cmd) 对 "cmd & echo $! > file" 组合不适用（& 后即返回，echo 属于后台任务）。
    /// 改用同步 shell 执行组合命令（后台启动 + echo 在前台完成，秒级返回）。
    private func runShellBackground2(cmd: String): Int32 {
        return runShellSync(cmd)
    }

    private func allowSleepLinux(): Unit {
        // 终止 systemd-inhibit 常驻进程
        if (inhibitPid > 0) {
            let r = runCatching {
                return executeWithOutput("kill", [inhibitPid.toString()])
            }
            match (r) {
                case _ => ()
            }
            inhibitPid = 0
        }
        if (!inhibitPidFile.isEmpty()) {
            deleteFileQuietly(inhibitPidFile)
            inhibitPidFile = ""
        }
        // 恢复屏保
        let xdg = runCatching {
            return executeWithOutput("xdg-screensaver", ["resume"])
        }
        match (xdg) {
            case Ok((code, _, _)) =>
                if (code == 0) {
                    return
                }
            case _ => ()
        }
        let xset = runCatching {
            return executeWithOutput("xset", ["s", "on", "dpms"])
        }
        match (xset) {
            case _ => ()
        }
    }

    // ------------------------------------------------------------------
    // macOS
    // ------------------------------------------------------------------

    private func keepAwakeMacos(): Bool {
        let tmpDir = if (let Some(t) <- getVariable("TMPDIR")) { t } else { "/tmp" }
        let pidFile = normalizePath("${tmpDir}/ppc-keepawake-${readSelfPid()}.pid")
        inhibitPidFile = pidFile
        let cmd = "nohup caffeinate -d -i -t 86400 >/dev/null 2>&1 & echo $! > '${pidFile}'"
        let rc = runShellSync(cmd)
        if (rc != 0) {
            return false
        }
        if (let Some(content) <- readTextFileQuietly(pidFile)) {
            match (parseI64(content.trimAscii())) {
                case Some(pid) =>
                    inhibitPid = pid
                    return true
                case None => ()
            }
        }
        return false
    }

    private func allowSleepMacos(): Unit {
        if (inhibitPid > 0) {
            let r = runCatching {
                return executeWithOutput("kill", [inhibitPid.toString()])
            }
            match (r) {
                case _ => ()
            }
            inhibitPid = 0
        }
        if (!inhibitPidFile.isEmpty()) {
            deleteFileQuietly(inhibitPidFile)
            inhibitPidFile = ""
        }
    }
}
