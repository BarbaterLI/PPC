package ppc_cache

/*
 * L1 内存缓存（对齐 Python: src/cache/memory.py）。
 *
 * - LRU 淘汰：HashMap + 手写双向链表（仓颉 std 无 LinkedHashMap），
 *   moveToEnd / popFront 均 O(1)，语义对齐 OrderedDict.move_to_end /
 *   popitem(last=False)
 * - 线程安全：ReentrantMutex（对齐 Python RLock——get 持锁时调用
 *   removeEntryLocked 亦持锁，必须可重入）
 * - 容量记账不变量：currentSizeBytesV == sum(entry.sizeBytes)
 * - 更新已存在键：先把键移到 MRU 再驱逐，绝不会弹出正在更新的键
 *   （对齐 Python 注释中的记账漂移修复）
 * - 零尺寸条目恒允许（不占容量）
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.sync.ReentrantMutex

public class MemoryCache {
    private let maxSizeBytes: Int64
    private let defaultTtlMs: Int64
    private let map = HashMap<String, LruNode>()
    private let mtx = ReentrantMutex()
    private var currentSizeBytesV = 0
    private var hits = 0
    private var misses = 0
    private var evictions = 0
    private var sets = 0
    private var deletes = 0
    // 过期清理节流（60s 一次，对齐 Python cleanup_expired）
    private var lastCleanupMs = 0

    // LRU 双向链表（带哨兵）
    private let head = LruNode.sentinel()
    private let tail = LruNode.sentinel()

    public init(maxSizeMb!: Int64 = 100, defaultTtlSec!: Float64 = 3600.0) {
        this.maxSizeBytes = maxSizeMb * 1024 * 1024
        this.defaultTtlMs = Int64(defaultTtlSec * 1000.0)
        this.head.next = Some(this.tail)
        this.tail.prev = Some(this.head)
    }

    /// 当前占用（线程安全）
    public func currentSizeBytes(): Int64 {
        synchronized (mtx) {
            return currentSizeBytesV
        }
    }

    /// 取值：None = 未命中/已过期；Some(CNone) = 缓存了 null
    public func get(key: String): ?CacheValue {
        synchronized (mtx) {
            match (map.get(key)) {
                case Some(node) =>
                    if (node.entry.isExpired(nowMsCache())) {
                        removeEntryLocked(key)
                        misses += 1
                        return None
                    }
                    node.entry.accessCount += 1
                    moveToEnd(node)
                    hits += 1
                    return Some(node.entry.value)
                case None =>
                    misses += 1
                    return None
            }
        }
    }

    /// 写入。ttlMs：None 用默认；0 表示永不过期。
    public func set(key: String, value: CacheValue, ttlMs!: ?Int64 = None): Bool {
        let ttl = match (ttlMs) {
            case Some(t) => t
            case None => defaultTtlMs
        }
        let now = nowMsCache()
        var expiresAt = Option<Int64>.None
        if (ttl != 0) {
            expiresAt = Some(now + ttl)
        }
        let sizeBytes = deepSize(value)
        synchronized (mtx) {
            match (map.get(key)) {
                case Some(node) =>
                    let netIncrease = sizeBytes - node.entry.sizeBytes
                    // 先移到 MRU 再驱逐：驱逐从 LRU 头进行，不会弹出正在更新的键
                    moveToEnd(node)
                    if (netIncrease > 0) {
                        while (currentSizeBytesV + netIncrease > maxSizeBytes && map.size > 1) {
                            evictLruLocked()
                        }
                        if (currentSizeBytesV + netIncrease > maxSizeBytes) {
                            return false // 更新目标过大：保留旧值
                        }
                    }
                    let newEntry = CacheEntry(key, value, now, expiresAt, node.entry.accessCount, sizeBytes)
                    node.entry = newEntry
                    moveToEnd(node)
                    currentSizeBytesV += netIncrease
                case None =>
                    // 零尺寸条目恒允许
                    if (sizeBytes > 0) {
                        while (currentSizeBytesV + sizeBytes > maxSizeBytes && map.size > 0) {
                            evictLruLocked()
                        }
                        if (currentSizeBytesV + sizeBytes > maxSizeBytes) {
                            return false
                        }
                    }
                    let entry = CacheEntry(key, value, now, expiresAt, 0, sizeBytes)
                    let node = LruNode(entry)
                    map.add(key, node)
                    linkEnd(node)
                    currentSizeBytesV += sizeBytes
            }
            sets += 1
            return true
        }
    }

    /// 删除
    public func delete(key: String): Bool {
        synchronized (mtx) {
            if (map.contains(key)) {
                removeEntryLocked(key)
                deletes += 1
                return true
            }
            return false
        }
    }

    /// 清空
    public func clear(): Unit {
        synchronized (mtx) {
            map.clear()
            head.next = Some(tail)
            tail.prev = Some(head)
            currentSizeBytesV = 0
        }
    }

    /// 全部键（无序）
    public func keys(): ArrayList<String> {
        synchronized (mtx) {
            let out = ArrayList<String>()
            for (k in map.keys()) {
                out.add(k)
            }
            return out
        }
    }

    /// 是否存在（过期视为不存在并顺带清除）
    public func contains(key: String): Bool {
        synchronized (mtx) {
            match (map.get(key)) {
                case Some(node) =>
                    if (node.entry.isExpired(nowMsCache())) {
                        removeEntryLocked(key)
                        return false
                    }
                    return true
                case None => return false
            }
        }
    }

    /// 清理过期条目（60 秒节流，对齐 Python cleanup_expired）
    public func cleanupExpired(): Int64 {
        var count = 0
        synchronized (mtx) {
            let now = nowMsCache()
            if (now - lastCleanupMs < 60_000) {
                return 0
            }
            lastCleanupMs = now
            let expired = ArrayList<String>()
            for ((k, node) in map) {
                if (node.entry.isExpired(now)) {
                    expired.add(k)
                }
            }
            for (k in expired) {
                removeEntryLocked(k)
                count += 1
            }
        }
        return count
    }

    /// 统计快照
    public func stats(): MemoryStats {
        synchronized (mtx) {
            let total = hits + misses
            let hitRate = if (total > 0) { Float64(hits) / Float64(total) } else { 0.0 }
            return MemoryStats(
                map.size, currentSizeBytesV, maxSizeBytes,
                if (maxSizeBytes > 0) { Float64(currentSizeBytesV) / Float64(maxSizeBytes) * 100.0 } else { 0.0 },
                hits, misses, hitRate, evictions, sets, deletes)
        }
    }

    // ---------------- 内部（须持锁） ----------------

    private func removeEntryLocked(key: String): Unit {
        match (map.get(key)) {
            case Some(node) =>
                unlink(node)
                map.remove(key)
                currentSizeBytesV -= node.entry.sizeBytes
            case None => ()
        }
    }

    private func evictLruLocked(): Unit {
        match (head.next) {
            case Some(first) =>
                if (first.isSentinel) {
                    return
                }
                unlink(first)
                map.remove(first.entry.key)
                currentSizeBytesV -= first.entry.sizeBytes
                evictions += 1
            case None => ()
        }
    }

    private func moveToEnd(node: LruNode): Unit {
        unlink(node)
        linkEnd(node)
    }

    private func unlink(node: LruNode): Unit {
        match (node.prev) {
            case Some(p) => p.next = node.next
            case None => ()
        }
        match (node.next) {
            case Some(n) => n.prev = node.prev
            case None => ()
        }
        node.prev = None
        node.next = None
    }

    private func linkEnd(node: LruNode): Unit {
        match (tail.prev) {
            case Some(last) =>
                last.next = Some(node)
                node.prev = Some(last)
            case None => ()
        }
        node.next = Some(tail)
        tail.prev = Some(node)
    }
}

/// 内存缓存统计快照（对齐 Python get_stats 的 dict）
public struct MemoryStats {
    let entriesCount: Int64
    let currentSizeBytes: Int64
    let maxSizeBytes: Int64
    let usagePercent: Float64
    let hits: Int64
    let misses: Int64
    let hitRate: Float64
    let evictions: Int64
    let sets: Int64
    let deletes: Int64

    init(entriesCount: Int64, currentSizeBytes: Int64, maxSizeBytes: Int64,
            usagePercent: Float64, hits: Int64, misses: Int64, hitRate: Float64,
            evictions: Int64, sets: Int64, deletes: Int64) {
        this.entriesCount = entriesCount
        this.currentSizeBytes = currentSizeBytes
        this.maxSizeBytes = maxSizeBytes
        this.usagePercent = usagePercent
        this.hits = hits
        this.misses = misses
        this.hitRate = hitRate
        this.evictions = evictions
        this.sets = sets
        this.deletes = deletes
    }
}

/// LRU 链表节点
class LruNode {
    var entry: CacheEntry
    var prev = Option<LruNode>.None
    var next = Option<LruNode>.None
    var isSentinel = false

    init(entry: CacheEntry) {
        this.entry = entry
    }

    private init() {
        this.entry = CacheEntry("", CNone, 0, None, 0, 0)
        this.isSentinel = true
    }

    static func sentinel(): LruNode {
        return LruNode()
    }
}

/// 缓存条目（对齐 Python CacheEntry；时间一律毫秒整数）
public struct CacheEntry {
    let key: String
    let value: CacheValue
    let createdAtMs: Int64
    let expiresAtMs: ?Int64
    var accessCount: Int64
    let sizeBytes: Int64

    init(key: String, value: CacheValue, createdAtMs: Int64, expiresAtMs: ?Int64,
            accessCount: Int64, sizeBytes: Int64) {
        this.key = key
        this.value = value
        this.createdAtMs = createdAtMs
        this.expiresAtMs = expiresAtMs
        this.accessCount = accessCount
        this.sizeBytes = sizeBytes
    }

    public func isExpired(now: Int64): Bool {
        match (expiresAtMs) {
            case Some(exp) => return now > exp
            case None => return false
        }
    }
}
