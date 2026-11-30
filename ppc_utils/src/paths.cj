package ppc_utils
import std.env.getVariable
import std.sync.Mutex

/*
 * 路径工具 —— 对齐 Python src/utils/paths.py
 * Nuitka 检测在仓颉原生编译下无意义，isNuitka() 恒 false（保留 API 形状）。
 * 项目根探测改为：PPC_ROOT 环境变量 > 可执行文件目录向上找标记 > 兜底。
 */

public const FILENAME_SANITIZE_ILLEGAL = "<>:\"/\\|?*"

/// 默认文件名最大长度
public const DEFAULT_FILENAME_MAX_LENGTH: Int64 = 100

/// 清洗后为空时的安全兜底名
public const DEFAULT_EMPTY_FILENAME = "untitled"

/// 非法字符 + C0 控制符判定（对齐 Python 正则 [<>:"/\\|?*\x00-\x1F]）
func isIllegalFilenameChar(c: UInt32): Bool {
    if (c < 0x20u32) {
        return true
    }
    return FILENAME_SANITIZE_ILLEGAL.toRuneArray().contains(Rune(c))
}

func isDotOrSpace(c: UInt32): Bool {
    return c == 0x2Eu32 || c == 0x20u32 // '.' or ' '
}

/// 清洗文件名：替换非法字符为 _，剥离首尾点/空格，截断后再次剥离尾部。
/// 对齐 Python sanitize_filename 的三段式行为（含截断后二次剥离）。
public func sanitizeFilename(filename: String, maxLength!: Int64 = DEFAULT_FILENAME_MAX_LENGTH): String {
    // 1. 替换非法字符
    let runes = filename.toRuneArray()
    var cleaned = StringBuilder()
    for (r in runes) {
        let u = UInt32(r)
        if (isIllegalFilenameChar(u)) {
            cleaned.append('_')
        } else {
            cleaned.append(r)
        }
    }
    var s = cleaned.toString()
    // 2. 剥离首尾 . 与空格
    s = stripLeadingTrailing(s)
    // 3. 截断（按 rune 计数对齐 Python 字符串切片；仓颉 size 为字节数）
    let runes2 = s.toRuneArray()
    if (Int64(runes2.size) > maxLength) {
        var nb = StringBuilder()
        for (i in 0..maxLength) {
            nb.append(runes2[i])
        }
        s = nb.toString()
    }
    // 4. 截断可能把尾部变成 "." 或空格 → 再次剥离
    s = stripTrailing(s)
    if (s.isEmpty()) {
        return DEFAULT_EMPTY_FILENAME
    }
    return s
}

func stripLeadingTrailing(s: String): String {
    var start = 0
    var end = s.size
    let ra = s.toRuneArray()
    while (start < end && isDotOrSpace(UInt32(ra[start]))) {
        start += 1
    }
    while (end > start && isDotOrSpace(UInt32(ra[end - 1]))) {
        end -= 1
    }
    if (start == 0 && end == s.size) {
        return s
    }
    var b = StringBuilder()
    for (i in start..end) {
        b.append(ra[i])
    }
    return b.toString()
}

func stripTrailing(s: String): String {
    var end = s.size
    let ra = s.toRuneArray()
    while (end > 0 && isDotOrSpace(UInt32(ra[end - 1]))) {
        end -= 1
    }
    if (end == s.size) {
        return s
    }
    if (end == 0) {
        return ""
    }
    var b = StringBuilder()
    for (i in 0..end) {
        b.append(ra[i])
    }
    return b.toString()
}

/// Nuitka 编译检测 —— 仓颉原生编译下恒为 false（保持 API 对等）
public func isNuitka(): Bool {
    return false
}

/*
 * 项目根缓存：顶层 let + Mutex 保护的 class 实例。
 */
class ProjectRootCache {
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

let projectRootCache = ProjectRootCache()

/// 返回项目根目录：
/// 1. 环境变量 PPC_ROOT（部署分发模式的显式指定）；
/// 2. 可执行文件所在目录向上查找含 cjpm.toml 或 .ppc-root 标记的目录；
/// 3. 兜底：当前工作目录。
public func getProjectRoot(): String {
    if (let Some(v) <- projectRootCache.get()) {
        return v
    }
    var root = ""
    if (let Some(envRoot) <- getVariable("PPC_ROOT")) {
        if (!envRoot.isEmpty()) {
            root = envRoot
        }
    }
    if (root.isEmpty()) {
        root = findRootFromExe()
    }
    if (root.isEmpty()) {
        root = getCurrentDirectory()
    }
    projectRootCache.set(root)
    return root
}

private func findRootFromExe(): String {
    let exe = getExecutablePath()
    if (exe.isEmpty()) {
        return ""
    }
    var dir = parentDir(exe)
    var guardCount = 0
    while (!dir.isEmpty() && guardCount < 32) {
        if (existsFile(joinPath(dir, "cjpm.toml")) || existsFile(joinPath(dir, ".ppc-root"))) {
            return dir
        }
        let parent = parentDir(dir)
        if (parent == dir) {
            break
        }
        dir = parent
        guardCount += 1
    }
    return ""
}
