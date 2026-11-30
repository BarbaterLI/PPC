package ppc_cache

/*
 * L2 磁盘缓存（对齐 Python: src/cache/disk.py）。
 *
 * - 元数据 metadata.json：懒保存（脏标记 + 30s 间隔 / 10 次操作阈值）
 * - 原子写：复用 ppc_utils.atomicWriteBytes（临时文件 + fsync + rename）
 * - 加载防护：条目路径必须位于缓存目录内（纯路径计算，不触盘——
 *   对齐 Python _is_within 的 normpath 判越界）；越界条目跳过
 * - 不在启动时 exists() 每条 stat（孤儿条目在 get 时按未命中剔除）
 * - 淘汰：按 lastAccessMs 选最旧
 * - 更新键先移出元数据再驱逐再写盘，写失败还原旧条目
 *   （对齐 Python 的二次扣减/溢出修复）
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.fs.{File, exists, Directory, removeIfExists}
import std.sync.ReentrantMutex
import std.time.DateTime
import stdx.crypto.digest.MD5
import stdx.encoding.json.{JsonValue, JsonObject, JsonString, JsonInt, JsonKind, JsonNull}
import ppc_utils.{atomicWriteBytes, normalizePath, existsFile}

func nowMsCache(): Int64 {
    DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()
}

func toHexLowerCache(b: Array<UInt8>): String {
    let digits = "0123456789abcdef"
    let sb = StringBuilder()
    for (i in 0..b.size) {
        let hi = (b[i] >> 4) & 0x0Fu8
        let lo = b[i] & 0x0Fu8
        sb.append(digits[Int64(hi)])
        sb.append(digits[Int64(lo)])
    }
    sb.toString()
}

/// 纯路径计算判断 path 是否在 root 内（对齐 Python _is_within：normpath 判越界，不触盘）
func isWithin(path: String, root: String): Bool {
    var norm = normalizePath(path)
    if (!norm.startsWith("/")) {
        norm = normalizePath("${root}/${norm}")
    }
    let rootNorm = normalizePath(root)
    if (norm == rootNorm) {
        return true
    }
    return norm.startsWith(rootNorm + "/")
}

public struct DiskCacheEntry {
    let key: String
    let filePath: String
    let createdAtMs: Int64
    let expiresAtMs: ?Int64
    let sizeBytes: Int64
    var accessCount: Int64
    var lastAccessMs: Int64

    init(key: String, filePath: String, createdAtMs: Int64, expiresAtMs: ?Int64,
            sizeBytes: Int64, accessCount: Int64, lastAccessMs: Int64) {
        this.key = key
        this.filePath = filePath
        this.createdAtMs = createdAtMs
        this.expiresAtMs = expiresAtMs
        this.sizeBytes = sizeBytes
        this.accessCount = accessCount
        this.lastAccessMs = lastAccessMs
    }

    func isExpired(now: Int64): Bool {
        match (expiresAtMs) {
            case Some(exp) => return now > exp
            case None => return false
        }
    }
}

public struct DiskStats {
    let entriesCount: Int64
    let currentSizeBytes: Int64
    let maxSizeBytes: Int64
    let usagePercent: Float64
    let cacheDir: String

    init(entriesCount: Int64, currentSizeBytes: Int64, maxSizeBytes: Int64,
            usagePercent: Float64, cacheDir: String) {
        this.entriesCount = entriesCount
        this.currentSizeBytes = currentSizeBytes
        this.maxSizeBytes = maxSizeBytes
        this.usagePercent = usagePercent
        this.cacheDir = cacheDir
    }
}

public class DiskCache {
    private let cacheDir: String
    private let maxSizeBytes: Int64
    private let mtx = ReentrantMutex()
    private let metadata = HashMap<String, DiskCacheEntry>()
    private var currentSizeBytesV = 0
    private let metadataFile: String
    private var metadataDirty = false
    private let metadataSaveIntervalMs: Int64
    private var lastMetadataSaveMs = 0
    private var metadataOpCount = 0
    private let saveMetadataThreshold = 10

    public init(cacheDir: String, maxSizeMb!: Int64 = 500, metadataSaveIntervalSec!: Float64 = 30.0) {
        this.cacheDir = normalizePath(cacheDir)
        this.maxSizeBytes = maxSizeMb * 1024 * 1024
        this.metadataFile = "${this.cacheDir}/metadata.json"
        this.metadataSaveIntervalMs = Int64(metadataSaveIntervalSec * 1000.0)
        ensureDir(this.cacheDir)
        this.lastMetadataSaveMs = nowMsCache()
        this.loadMetadata()
    }

    public func currentSizeBytes(): Int64 {
        synchronized (mtx) {
            return currentSizeBytesV
        }
    }

    /// 取值：读文件；孤儿/过期/损坏条目按未命中剔除
    public func get(key: String): ?Array<UInt8> {
        synchronized (mtx) {
            match (metadata.get(key)) {
                case Some(entry) =>
                    let now = nowMsCache()
                    if (entry.isExpired(now)) {
                        removeEntryLocked(key)
                        return None
                    }
                    if (!existsFile(entry.filePath)) {
                        // 孤儿条目：文件已丢，顺带剔除（对齐 Python 的免费检查）
                        removeEntryLocked(key)
                        return None
                    }
                    let r = readBytesQuietly(entry.filePath)
                    match (r) {
                        case Some(data) =>
                            var e = entry // struct 值语义：改副本再写回
                            e.accessCount += 1
                            e.lastAccessMs = now
                            metadata.add(key, e)
                            markMetadataDirtyLocked()
                            return Some(data)
                        case None => return None
                    }
                case None => return None
            }
        }
    }

    /// 写入。ttlMs：None 或 0 表示永不过期。
    public func set(key: String, value: Array<UInt8>, ttlMs!: ?Int64 = None): Bool {
        let now = nowMsCache()
        var expiresAt = Option<Int64>.None
        match (ttlMs) {
            case Some(t) =>
                if (t != 0) {
                    expiresAt = Some(now + t)
                }
            case None => ()
        }
        let sizeBytes = value.size
        let filePath = "${cacheDir}/${keyToFilename(key)}"
        synchronized (mtx) {
            // 先移出旧条目并扣减尺寸（防驱逐循环二次扣减，对齐 Python 修复）
            var oldEntry = Option<DiskCacheEntry>.None
            match (metadata.get(key)) {
                case Some(old) =>
                    oldEntry = Some(old)
                    metadata.remove(key)
                    currentSizeBytesV -= old.sizeBytes
                case None => ()
            }
            while (currentSizeBytesV + sizeBytes > maxSizeBytes && metadata.size > 0) {
                evictIfNeededLocked()
            }
            if (currentSizeBytesV + sizeBytes > maxSizeBytes) {
                // 空间不足：还原旧条目
                match (oldEntry) {
                    case Some(old) =>
                        metadata.add(key, old)
                        currentSizeBytesV += old.sizeBytes
                    case None => ()
                }
                return false
            }
            let w = writeBytesQuietly(filePath, value)
            match (w) {
                case true =>
                    let entry = DiskCacheEntry(key, filePath, now, expiresAt, sizeBytes, 0, now)
                    metadata.add(key, entry)
                    currentSizeBytesV += sizeBytes
                    markMetadataDirtyLocked()
                    return true
                case false =>
                    match (oldEntry) {
                        case Some(old) =>
                            metadata.add(key, old)
                            currentSizeBytesV += old.sizeBytes
                        case None => ()
                    }
                    return false
            }
        }
    }

    public func delete(key: String): Bool {
        synchronized (mtx) {
            return removeEntryLocked(key)
        }
    }

    public func clear(): Unit {
        synchronized (mtx) {
            for ((_, entry) in metadata) {
                removeIfExists(entry.filePath)
            }
            metadata.clear()
            currentSizeBytesV = 0
            saveMetadataLocked()
            removeIfExists(metadataFile)
        }
    }

    public func keys(): ArrayList<String> {
        synchronized (mtx) {
            let out = ArrayList<String>()
            for (k in metadata.keys()) {
                out.add(k)
            }
            return out
        }
    }

    public func cleanupExpired(): Int64 {
        var count = 0
        synchronized (mtx) {
            let now = nowMsCache()
            let expired = ArrayList<String>()
            for ((k, e) in metadata) {
                if (e.isExpired(now)) {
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

    public func stats(): DiskStats {
        synchronized (mtx) {
            return DiskStats(
                metadata.size, currentSizeBytesV, maxSizeBytes,
                if (maxSizeBytes > 0) { Float64(currentSizeBytesV) / Float64(maxSizeBytes) * 100.0 } else { 0.0 },
                cacheDir)
        }
    }

    /// 立即保存元数据（测试与收尾用）
    public func flushMetadata(): Unit {
        synchronized (mtx) {
            saveMetadataLocked()
        }
    }

    // ---------------- 内部（须持锁） ----------------

    private func removeEntryLocked(key: String): Bool {
        match (metadata.get(key)) {
            case Some(entry) =>
                metadata.remove(key)
                currentSizeBytesV -= entry.sizeBytes
                removeIfExists(entry.filePath)
                markMetadataDirtyLocked()
                return true
            case None => return false
        }
    }

    private func evictIfNeededLocked(): Unit {
        if (metadata.size == 0) {
            return
        }
        var oldestKey = ""
        var oldestTs = Int64.Max
        for ((k, e) in metadata) {
            if (e.lastAccessMs < oldestTs) {
                oldestTs = e.lastAccessMs
                oldestKey = k
            }
        }
        if (oldestKey.size > 0) {
            removeEntryLocked(oldestKey)
        }
    }

    private func markMetadataDirtyLocked(): Unit {
        metadataDirty = true
        metadataOpCount += 1
        let now = nowMsCache()
        if (metadataDirty && (now - lastMetadataSaveMs >= metadataSaveIntervalMs ||
                metadataOpCount >= saveMetadataThreshold)) {
            saveMetadataLocked()
        }
    }

    private func saveMetadataLocked(): Unit {
        try {
            let root = JsonObject()
            for ((k, e) in metadata) {
                let o = JsonObject()
                o.put("file_path", JsonString(e.filePath))
                o.put("created_at", JsonInt(e.createdAtMs))
                match (e.expiresAtMs) {
                    case Some(exp) => o.put("expires_at", JsonInt(exp))
                    case None => o.put("expires_at", JsonNull())
                }
                o.put("size_bytes", JsonInt(e.sizeBytes))
                o.put("access_count", JsonInt(e.accessCount))
                o.put("last_access_time", JsonInt(e.lastAccessMs))
                root.put(k, o)
            }
            let text = root.toJsonString()
            atomicWriteBytes(metadataFile, text.toArray())
            metadataDirty = false
            lastMetadataSaveMs = nowMsCache()
            metadataOpCount = 0
        } catch (_: Exception) {
            // 保留旧的完整 metadata.json（原子写保证半截 JSON 不会落盘）
        }
    }

    private func loadMetadata(): Unit {
        synchronized (mtx) {
            if (!existsFile(metadataFile)) {
                return
            }
            try {
                let text = String.fromUtf8(File.readFrom(metadataFile))
                let parsed = JsonValue.fromStr(text)
                let obj = parsed.asObject()
                let fields = obj.getFields()
                for ((k, v) in fields) {
                    let vo = v.asObject()
                    var filePath = ""
                    match (vo.get("file_path")) {
                        case Some(f) => filePath = f.asString().getValue()
                        case None => continue
                    }
                    // 路径越界防护（纯路径计算，不触盘）
                    if (!isWithin(filePath, cacheDir)) {
                        continue
                    }
                    var createdAt = 0
                    match (vo.get("created_at")) {
                        case Some(c) => createdAt = c.asInt().getValue()
                        case None => ()
                    }
                    var expiresAt = Option<Int64>.None
                    match (vo.get("expires_at")) {
                        case Some(e) =>
                            match (e.kind()) {
                                case JsonKind.JsNull => ()
                                case _ => expiresAt = Some(e.asInt().getValue())
                            }
                        case None => ()
                    }
                    var sizeBytes = 0
                    match (vo.get("size_bytes")) {
                        case Some(sz) => sizeBytes = sz.asInt().getValue()
                        case None => ()
                    }
                    var accessCount = 0
                    match (vo.get("access_count")) {
                        case Some(ac) => accessCount = ac.asInt().getValue()
                        case None => ()
                    }
                    var lastAccess = 0
                    match (vo.get("last_access_time")) {
                        case Some(la) => lastAccess = la.asInt().getValue()
                        case None => ()
                    }
                    let entry = DiskCacheEntry(k, filePath, createdAt, expiresAt, sizeBytes, accessCount, lastAccess)
                    metadata.add(k, entry)
                    currentSizeBytesV += sizeBytes
                }
            } catch (_: Exception) {
                metadata.clear()
                currentSizeBytesV = 0
            }
        }
    }

    private func keyToFilename(key: String): String {
        let h = MD5()
        h.write(key.toArray())
        return "cache_${toHexLowerCache(h.finish())}.bin"
    }
}

// ---------------- 文件小助手 ----------------

private func ensureDir(dir: String): Unit {
    if (!exists(dir)) {
        try {
            Directory.create(dir, recursive: true)
        } catch (_: Exception) {
            // 竞态下并发创建失败可忽略
        }
    }
}

private func readBytesQuietly(path: String): ?Array<UInt8> {
    try {
        return Some(File.readFrom(path))
    } catch (_: Exception) {
        return None
    }
}

private func writeBytesQuietly(path: String, data: Array<UInt8>): Bool {
    try {
        let f = File.create(path)
        try {
            f.write(data)
            f.flush()
        } finally {
            f.close()
        }
        return true
    } catch (_: Exception) {
        return false
    }
}
