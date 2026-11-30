package ppc_extensions

/*
 * 扩展发现与加载顺序解析（M5 / T5.1a）。
 *
 * 对齐 Python: src/extensions/discovery.py。
 *  - discoverExtensions：扫描扩展目录（manifest.yml 包目录 + *.ext 单文件；
 *    跳过框架模块与 "." 开头事务目录）
 *  - ExtensionDiscovery.resolveLoadOrder：Kahn 拓扑排序（最小索引优先，
 *    保证稳定序）；缺失依赖与循环依赖跳过
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.fs.Directory
import std.fs.exists

public enum DiscoveredKind {
    | DPackage // 含 manifest.yml 的包目录
    | DFile    // 单文件扩展（*.ext 清单文件）

    public func code(): String {
        match (this) {
            case DPackage => "package"
            case DFile => "file"
        }
    }
}

public class DiscoveredExt {
    public let kind: DiscoveredKind
    public let path: String
    public var name: String = ""
    public var deps: ArrayList<String> = ArrayList<String>()

    public init(kind: DiscoveredKind, path: String) {
        this.kind = kind
        this.path = path
    }
}

// 框架自身模块名，不应被当作扩展扫描（对齐 Python FRAMEWORK_MODULES）
let FRAMEWORK_MODULE_NAMES = [
    "base", "loader", "package", "sandbox", "scanner", "security",
    "executable_adapter", "ipc", "manifest",
    "discovery", "security_scan", "ipc_bridge", "resource_monitor",
    "process_manager", "sandbox_proxies", "package_ops", "package_validation",
    "lifecycle", "loader_support"
]

func isFrameworkModule(name: String): Bool {
    for (m in FRAMEWORK_MODULE_NAMES) {
        if (m == name) {
            return true
        }
    }
    return false
}

func lastSegment(p: String): String {
    match (p.lastIndexOf("/")) {
        case Some(i) => p[(i + 1)..p.size]
        case None => p
    }
}

func stemName(p: String): String {
    var b = lastSegment(p)
    match (b.lastIndexOf(".")) {
        case Some(i) =>
            if (i > 0) {
                b = b[0..i]
            }
        case None => ()
    }
    return b
}

// 扫描单个扩展目录（仅直接子项；不递归）
public func discoverExtensions(directory: String): ArrayList<DiscoveredExt> {
    // 1. 收集直接子项（walk 回调 + 前缀过滤；文件名排序保证稳定序）
    let children = ArrayList<String>() // 完整路径
    if (exists(directory)) {
        var prefixTmp = directory
        if (prefixTmp.endsWith("/")) {
            prefixTmp = prefixTmp[0..prefixTmp.size - 1]
        }
        let prefix = prefixTmp + "/"
        try {
            Directory.walk(directory, { info =>
                let p = info.path.toString()
                if (p != directory && p.startsWith(prefix)) {
                    let rel = p[prefix.size..p.size]
                    if (!rel.contains("/")) {
                        children.add(p)
                    }
                }
                true
            })
        } catch (_: Exception) {
            // 扫描失败 → 返回已发现部分（fallback 原则）
        }
    }
    // 插入排序（子项数量小）
    var i = 1
    while (i < children.size) {
        var j = i
        while (j > 0 && lastSegment(children[j - 1]) > lastSegment(children[j])) {
            let t = children[j - 1]
            children[j - 1] = children[j]
            children[j] = t
            j -= 1
        }
        i += 1
    }

    // 2. 分类
    let discovered = ArrayList<DiscoveredExt>()
    for (p in children) {
        let name = lastSegment(p)
        if (name.startsWith(".")) {
            continue // 安装事务目录（.tmp-* / .old-*）对加载器不可见
        }
        if (name.startsWith("_")) {
            continue
        }
        if (exists(p + "/manifest.yml")) {
            // 包目录
            if (isFrameworkModule(name)) {
                continue
            }
            let d = DiscoveredExt(DPackage, p)
            match (readManifestFromDir(p)) {
                case Some(m) =>
                    d.name = m.name
                    d.deps = m.dependencies
                case None =>
                    d.name = name // manifest 无效：回退目录名（对齐 Python）
            }
            discovered.add(d)
        } else if (name.endsWith(".ext")) {
            // 单文件扩展
            if (isFrameworkModule(stemName(name))) {
                continue
            }
            let d = DiscoveredExt(DFile, p)
            d.name = stemName(name)
            discovered.add(d)
        }
    }
    return discovered
}

public class ExtensionDiscovery {
    // 依赖拓扑排序（Kahn；最小原始索引优先保证稳定性）
    public func resolveLoadOrder(extensions: ArrayList<DiscoveredExt>): ArrayList<DiscoveredExt> {
        if (extensions.isEmpty()) {
            return ArrayList<DiscoveredExt>()
        }
        let n = extensions.size

        // 1. 名称 -> 索引（重名保留第一个）
        let nameToIndex = HashMap<String, Int64>()
        for (i in 0..n) {
            let nm = extensions[i].name
            if (nm.isEmpty()) {
                continue
            }
            if (!nameToIndex.contains(nm)) {
                nameToIndex.add(nm, Int64(i))
            }
        }

        // 2. 缺失依赖检测：跳过依赖了不存在扩展的项
        var skipped = Array<Bool>(n, { _: Int64 => false })
        for (i in 0..n) {
            for (dep in extensions[i].deps) {
                if (!nameToIndex.contains(dep)) {
                    skipped[i] = true
                    break
                }
            }
        }

        // 3. 邻接表与入度（边方向：dep -> ext，dep 先加载）
        //    自依赖视作环 → 跳过（对齐 Python 循环依赖处理）
        var inDeg = Array<Int64>(n, { _: Int64 => 0 })
        let adj = ArrayList<ArrayList<Int64>>()
        for (_ in 0..n) {
            adj.add(ArrayList<Int64>())
        }
        for (i in 0..n) {
            if (skipped[i]) {
                continue
            }
            for (dep in extensions[i].deps) {
                match (nameToIndex.get(dep)) {
                    case Some(di) =>
                        if (di == Int64(i)) {
                            skipped[i] = true // 自依赖 = 环
                        } else if (!skipped[Int64(di)]) {
                            adj[Int64(di)].add(Int64(i))
                            inDeg[i] += 1
                        }
                    case None => ()
                }
            }
        }

        // 4. Kahn：重复取最小索引的零入度节点（O(n²)，扩展数量小）
        var visited = Array<Bool>(n, { _: Int64 => false })
        let order = ArrayList<Int64>()
        var remaining = 0
        for (i in 0..n) {
            if (!skipped[i]) {
                remaining += 1
            }
        }
        while (order.size < remaining) {
            var pick = -1
            for (i in 0..n) {
                if (!skipped[i] && !visited[i] && inDeg[i] == 0) {
                    pick = Int64(i)
                    break
                }
            }
            if (pick < 0) {
                break // 剩余为环（含自依赖）
            }
            visited[pick] = true
            order.add(pick)
            for (k in 0..adj[pick].size) {
                let nb = adj[pick][k]
                inDeg[Int64(nb)] -= 1
            }
        }

        // 5. 循环依赖（含自依赖）：未访问的活跃节点跳过
        let out = ArrayList<DiscoveredExt>()
        for (i in order) {
            out.add(extensions[Int64(i)])
        }
        return out
    }
}
