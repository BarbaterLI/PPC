package ppc_cache

/*
 * 缓存失效策略（对齐 Python: src/cache/eviction.py）。
 * - 模式失效：注册通配模式（支持 * 与 ?），失效时删除命中键
 * - 依赖失效：源键变更时失效依赖键（含反向索引清理）
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.collection.HashSet
import std.sync.ReentrantMutex

public class CacheInvalidator {
    private let patterns = HashMap<String, HashSet<String>>()
    private let dependencies = HashMap<String, HashSet<String>>()
    private let reverseDeps = HashMap<String, HashSet<String>>()
    private let mtx = ReentrantMutex()

    /// 注册失效模式
    public func registerPattern(pattern: String): Unit {
        synchronized (mtx) {
            if (!patterns.contains(pattern)) {
                patterns.add(pattern, HashSet<String>())
            }
        }
    }

    /// 把键加入模式
    public func addKeyToPattern(pattern: String, key: String): Unit {
        synchronized (mtx) {
            if (!patterns.contains(pattern)) {
                patterns.add(pattern, HashSet<String>())
            }
            patterns.get(pattern).getOrThrow().add(key)
        }
    }

    /// 注册依赖：sourceKey 变更时失效 dependentKey
    public func registerDependency(sourceKey: String, dependentKey: String): Unit {
        synchronized (mtx) {
            if (!dependencies.contains(sourceKey)) {
                dependencies.add(sourceKey, HashSet<String>())
            }
            dependencies.get(sourceKey).getOrThrow().add(dependentKey)
            if (!reverseDeps.contains(dependentKey)) {
                reverseDeps.add(dependentKey, HashSet<String>())
            }
            reverseDeps.get(dependentKey).getOrThrow().add(sourceKey)
        }
    }

    /// 模式失效：返回失效条数（cache 为宿主多级缓存）
    public func invalidatePattern(cache: MultiLevelCache, pattern: String): Int64 {
        var count = 0
        var toInvalidate = HashSet<String>()
        synchronized (mtx) {
            match (patterns.get(pattern)) {
                case Some(keys) =>
                    for (k in keys) {
                        toInvalidate.add(k)
                    }
                    keys.clear()
                case None => ()
            }
            // 扫描全量键做通配匹配（对齐 Python fnmatch 路径）
            let allKeys = cache.keys()
            for (k in allKeys) {
                if (globMatch(pattern, k)) {
                    toInvalidate.add(k)
                }
            }
        }
        for (k in toInvalidate) {
            if (cache.delete(k)) {
                count += 1
            }
        }
        return count
    }

    /// 源键变更 → 失效依赖键；cache 为 None 时仅返回受影响键列表
    public func invalidateOnChange(sourceKey: String, cache!: ?MultiLevelCache = None): ArrayList<String> {
        var dependents = ArrayList<String>()
        synchronized (mtx) {
            match (dependencies.get(sourceKey)) {
                case Some(deps) =>
                    for (d in deps) {
                        dependents.add(d)
                    }
                case None => ()
            }
        }
        match (cache) {
            case Some(c) =>
                let deleted = ArrayList<String>()
                for (k in dependents) {
                    if (c.delete(k)) {
                        deleted.add(k)
                    }
                }
                return deleted
            case None => return dependents
        }
    }

    /// 取依赖键集合（拷贝）
    public func getDependents(sourceKey: String): HashSet<String> {
        synchronized (mtx) {
            let out = HashSet<String>()
            match (dependencies.get(sourceKey)) {
                case Some(deps) =>
                    for (d in deps) {
                        out.add(d)
                    }
                case None => ()
            }
            return out
        }
    }

    /// 从全部模式与依赖索引中摘除键
    public func removeKey(key: String): Unit {
        synchronized (mtx) {
            for ((_, keys) in patterns) {
                keys.remove(key)
            }
            match (reverseDeps.get(key)) {
                case Some(sources) =>
                    for (src in sources) {
                        match (dependencies.get(src)) {
                            case Some(deps) => deps.remove(key)
                            case None => ()
                        }
                    }
                    reverseDeps.remove(key)
                case None => ()
            }
        }
    }

    /// 清空全部失效策略
    public func clear(): Unit {
        synchronized (mtx) {
            patterns.clear()
            dependencies.clear()
            reverseDeps.clear()
        }
    }
}

/// 极简通配匹配（支持 * 与 ?；对齐 fnmatch 的常用子集，不支持字符类 []）
public func globMatch(pattern: String, text: String): Bool {
    let p = pattern.toRuneArray()
    let t = text.toRuneArray()
    globMatchInner(p, 0, t, 0)
}

private func globMatchInner(p: Array<Rune>, pi: Int64, t: Array<Rune>, ti: Int64): Bool {
    if (pi == p.size) {
        return ti == t.size
    }
    if (p[pi] == r'*') {
        // 连续 * 合并
        var next = pi
        while (next < p.size && p[next] == r'*') {
            next += 1
        }
        if (next == p.size) {
            return true
        }
        var k = ti
        while (k <= t.size) {
            if (globMatchInner(p, next, t, k)) {
                return true
            }
            k += 1
        }
        return false
    }
    if (ti == t.size) {
        return false
    }
    if (p[pi] == r'?' || p[pi] == t[ti]) {
        return globMatchInner(p, pi + 1, t, ti + 1)
    }
    return false
}
