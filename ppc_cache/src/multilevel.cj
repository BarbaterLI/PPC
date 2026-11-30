package ppc_cache

/*
 * 多级缓存协调器（对齐 Python: src/cache/multilevel.py + multilevel_cache.py）。
 *
 * - 读：L1 → L2；L2 命中回填 L1
 * - 写：默认双写；CBytes 等无法无损 JSON 化的值跳过 L2（保留 L1，并删除
 *   同键旧 L2 条目，避免 L1 淘汰后读到陈旧异型数据——对齐 Python S4）
 * - 损坏 L2 条目：反序列化失败即删除，防止反复失败
 * - 后台清理线程：周期清理两级过期条目（stop 为毫秒级响应：500ms 轮询旗标）
 * - 全局单例：getCache / resetCache
 */

import std.collection.ArrayList
import std.collection.HashSet
import std.sync.{ReentrantMutex, AtomicBool}
import stdx.encoding.json.{JsonValue, JsonObject, JsonInt, JsonFloat}
import ppc_utils.normalizePath

public class MultiLevelCache {
    public let l1: MemoryCache
    public let l2: DiskCache
    private let statsObj = MultiLevelCacheStats()
    private let invalidator = CacheInvalidator()
    private let mtx = ReentrantMutex()
    private let cleanupIntervalMs: Int64
    private var running = AtomicBool(false)
    private var cleanupThread = Option<Future<Unit>>.None

    public init(l1MaxSizeMb!: Int64 = 100, l1DefaultTtlSec!: Float64 = 3600.0,
            l2CacheDir!: String = ".cache/ppc", l2MaxSizeMb!: Int64 = 500,
            cleanupIntervalSec!: Float64 = 300.0) {
        this.l1 = MemoryCache(maxSizeMb: l1MaxSizeMb, defaultTtlSec: l1DefaultTtlSec)
        this.l2 = DiskCache(normalizePath(l2CacheDir), maxSizeMb: l2MaxSizeMb, metadataSaveIntervalSec: 30.0)
        this.cleanupIntervalMs = Int64(cleanupIntervalSec * 1000.0)
    }

    /// 取值：L1 → L2（L2 命中回填 L1）
    public func get(key: String): ?CacheValue {
        match (l1.get(key)) {
            case Some(v) =>
                synchronized (mtx) { statsObj.addL1Hit() }
                return Some(v)
            case None =>
                synchronized (mtx) { statsObj.addL1Miss() }
        }
        match (l2.get(key)) {
            case Some(raw) =>
                synchronized (mtx) { statsObj.addL2Hit() }
                try {
                    let decoded = jsonToCacheValue(JsonValue.fromStr(String.fromUtf8(raw)))
                    l1.set(key, decoded)
                    return Some(decoded)
                } catch (_: Exception) {
                    // 损坏条目：删除，避免后续反复失败
                    l2.delete(key)
                    synchronized (mtx) { statsObj.addL2Miss() }
                    return None
                }
            case None =>
                synchronized (mtx) { statsObj.addL2Miss() }
                return None
        }
    }

    /// 写入。levels 为 None 时双写。
    public func set(key: String, value: CacheValue, ttlMs!: ?Int64 = None,
            levels!: ?Array<CacheLevel> = None): Bool {
        let lv = match (levels) {
            case Some(l) => l
            case None => [CacheLevel.L1Memory, CacheLevel.L2Disk]
        }
        var success = true
        synchronized (mtx) {
            statsObj.addSet()
            let oldL1 = l1.currentSizeBytes()
            let oldL2 = l2.currentSizeBytes()
            var wantL1 = false
            var wantL2 = false
            for (x in lv) {
                match (x) {
                    case CacheLevel.L1Memory => wantL1 = true
                    case CacheLevel.L2Disk => wantL2 = true
                }
            }
            if (wantL1 && !l1.set(key, value, ttlMs: ttlMs)) {
                success = false
            }
            if (wantL2) {
                match (cacheValueToJson(value)) {
                    case Some(j) =>
                        let raw = j.toJsonString().toArray()
                        if (!l2.set(key, raw, ttlMs: ttlMs)) {
                            success = false
                        }
                    case None =>
                        // 无法无损序列化：跳过 L2，并删除同键旧 L2 条目（防陈旧异型回读）
                        l2.delete(key)
                }
            }
            if (success) {
                let d1 = l1.currentSizeBytes() - oldL1
                let d2 = l2.currentSizeBytes() - oldL2
                statsObj.addSizeDelta(d1 + d2)
            }
        }
        return success
    }

    /// 删除（两级 + 失效索引）
    public func delete(key: String): Bool {
        synchronized (mtx) {
            statsObj.addDelete()
            let l1Deleted = l1.delete(key)
            let l2Deleted = l2.delete(key)
            invalidator.removeKey(key)
            return l1Deleted || l2Deleted
        }
    }

    /// 模式失效
    public func invalidate(pattern: String): Int64 {
        return invalidator.invalidatePattern(this, pattern)
    }

    /// 全部键（两级并集）
    public func keys(): ArrayList<String> {
        let set = HashSet<String>()
        for (k in l1.keys()) {
            set.add(k)
        }
        for (k in l2.keys()) {
            set.add(k)
        }
        let out = ArrayList<String>()
        for (k in set) {
            out.add(k)
        }
        return out
    }

    /// 统计（JSON：顶层多级计数 + l1/l2 分层快照）
    public func getStats(): JsonValue {
        synchronized (mtx) {
            let o = statsObj.toJson()
            o.put("l1", l1StatsJson(l1.stats()))
            o.put("l2", l2StatsJson(l2.stats()))
            return o
        }
    }

    /// 清空
    public func clear(): Unit {
        l1.clear()
        l2.clear()
        invalidator.clear()
        synchronized (mtx) {
            statsObj.reset()
        }
    }

    /// 注册依赖
    public func registerDependency(sourceKey: String, dependentKey: String): Unit {
        invalidator.registerDependency(sourceKey, dependentKey)
    }

    /// 注册「键属于某模式」
    public func registerPattern(pattern: String, key: String): Unit {
        invalidator.registerPattern(pattern)
        invalidator.addKeyToPattern(pattern, key)
    }

    /// 启动后台清理线程
    public func startCleanupThread(): Unit {
        if (running.load()) {
            return
        }
        running.store(true)
        let intervalMs = this.cleanupIntervalMs
        let flag = this.running
        let l1c = this.l1
        let l2c = this.l2
        cleanupThread = Some(spawn {
            while (flag.load()) {
                // 500ms 粒度轮询停止旗标（stop 毫秒级响应，对齐 Python Event.wait）
                var waited = 0
                while (flag.load() && waited < intervalMs) {
                    sleep(Duration.millisecond * 500)
                    waited += 500
                }
                if (!flag.load()) {
                    break
                }
                try {
                    l1c.cleanupExpired()
                    l2c.cleanupExpired()
                } catch (_: Exception) {
                    // 清理失败不终止线程
                }
            }
        })
    }

    /// 停止后台清理线程（5s 超时等待）
    public func stopCleanupThread(): Unit {
        running.store(false)
        match (cleanupThread) {
            case Some(f) =>
                try {
                    f.get(Duration.second * 5)
                } catch (_: Exception) {
                    // 超时或线程异常：放弃等待（旗标已置，线程将在 ≤500ms 内退出）
                }
            case None => ()
        }
    }
}

// ---------------- 全局单例（对齐 get_cache / reset_cache） ----------------

private let globalCacheLock = ReentrantMutex()
private var globalCache = Option<MultiLevelCache>.None

/// 全局缓存实例（惰性创建）
public func getCache(): MultiLevelCache {
    synchronized (globalCacheLock) {
        match (globalCache) {
            case Some(c) => return c
            case None => ()
        }
    }
    let c = MultiLevelCache()
    synchronized (globalCacheLock) {
        match (globalCache) {
            case Some(existing) => return existing
            case None =>
                globalCache = Some(c)
                return c
        }
    }
}

/// 重置全局缓存实例（停止线程并清空）
public func resetCache(): Unit {
    synchronized (globalCacheLock) {
        match (globalCache) {
            case Some(c) =>
                c.stopCleanupThread()
                c.clear()
            case None => ()
        }
        globalCache = None
    }
}

/// 工厂（对齐 create_default_cache）
public func createDefaultCache(cacheDir!: ?String = None, l1SizeMb!: Int64 = 100,
        l2SizeMb!: Int64 = 500): MultiLevelCache {
    let dir = match (cacheDir) {
        case Some(d) => d
        case None => ".cache/ppc"
    }
    return MultiLevelCache(l1MaxSizeMb: l1SizeMb, l1DefaultTtlSec: 3600.0,
        l2CacheDir: dir, l2MaxSizeMb: l2SizeMb, cleanupIntervalSec: 300.0)
}

/// MemoryStats → JsonObject
func l1StatsJson(s: MemoryStats): JsonObject {
    let o = JsonObject()
    o.put("entries_count", JsonInt(s.entriesCount))
    o.put("current_size_bytes", JsonInt(s.currentSizeBytes))
    o.put("max_size_bytes", JsonInt(s.maxSizeBytes))
    o.put("usage_percent", JsonFloat(s.usagePercent))
    o.put("hits", JsonInt(s.hits))
    o.put("misses", JsonInt(s.misses))
    o.put("hit_rate", JsonFloat(s.hitRate))
    o.put("evictions", JsonInt(s.evictions))
    o.put("sets", JsonInt(s.sets))
    o.put("deletes", JsonInt(s.deletes))
    return o
}

/// DiskStats → JsonObject
func l2StatsJson(s: DiskStats): JsonObject {
    let o = JsonObject()
    o.put("entries_count", JsonInt(s.entriesCount))
    o.put("current_size_bytes", JsonInt(s.currentSizeBytes))
    o.put("max_size_bytes", JsonInt(s.maxSizeBytes))
    o.put("usage_percent", JsonFloat(s.usagePercent))
    return o
}
