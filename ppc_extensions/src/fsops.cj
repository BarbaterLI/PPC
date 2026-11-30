package ppc_extensions

/*
 * 扩展包文件系统工具（M5 / T5.1a）。
 *  - rmrf：递归删除目录/文件（std.fs.remove recursive；对齐 Python
 *    shutil.rmtree(ignore_errors=True)）
 *  - copyTree：递归复制目录（std.fs.copy；安装/升级用）
 *  - appendText / readTextOpt：文件读写便捷封装（失败静默/返回 None）
 */

import std.collection.ArrayList
import std.fs.copy
import std.fs.exists
import std.fs.remove
import std.fs.File
import std.fs.FileInfo
import std.fs.Directory

// 递归删除（失败静默；对齐 Python rmtree(ignore_errors=True)）
public func rmrf(path: String): Unit {
    if (!exists(path)) {
        return
    }
    try {
        remove(path, recursive: true)
    } catch (_: Exception) {}
}

// 递归复制目录 src → dst（overwrite=true 时覆盖已存在目标）
public func copyTree(src: String, dst: String, overwrite!: Bool = true): Bool {
    if (!exists(src)) {
        return false
    }
    try {
        copy(src, to: dst, overwrite: overwrite)
        return true
    } catch (_: Exception) {
        return false
    }
}

// 列出目录直接子项（不存在返回空；对齐 Python Path.iterdir 容错）
public func listChildren(dir: String): ArrayList<FileInfo> {
    let out = ArrayList<FileInfo>()
    if (!exists(dir)) {
        return out
    }
    try {
        for (e in Directory.readFrom(dir)) {
            out.add(e)
        }
    } catch (_: Exception) {}
    return out
}

// 追加写文本（失败静默）
public func appendText(path: String, text: String): Unit {
    try {
        File.appendTo(path, text.toArray())
    } catch (_: Exception) {}
}

// 读文本（失败/不存在返回 None）
public func readTextOpt(path: String): ?String {
    try {
        return Some(String.fromUtf8(File.readFrom(path)))
    } catch (_: Exception) {
        return None
    }
}

// 写文本（覆盖；失败静默）
public func writeTextBestEffort(path: String, text: String): Unit {
    try {
        File.writeTo(path, text.toArray())
    } catch (_: Exception) {}
}

// 确保目录存在
public func ensureDir(path: String): Unit {
    if (!exists(path)) {
        try {
            Directory.create(path, recursive: true)
        } catch (_: Exception) {}
    }
}
