package ppc_cache

/*
 * 多级缓存统计（对齐 Python: src/cache/stats.py）。
 */

import stdx.encoding.json.{JsonObject, JsonInt}

public class MultiLevelCacheStats {
    private var l1Hits = 0
    private var l1Misses = 0
    private var l2Hits = 0
    private var l2Misses = 0
    private var totalSets = 0
    private var totalDeletes = 0
    private var totalEvictions = 0
    private var totalSizeBytes = 0

    func addL1Hit(): Unit { l1Hits += 1 }
    func addL1Miss(): Unit { l1Misses += 1 }
    func addL2Hit(): Unit { l2Hits += 1 }
    func addL2Miss(): Unit { l2Misses += 1 }
    func addSet(): Unit { totalSets += 1 }
    func addDelete(): Unit { totalDeletes += 1 }
    func addEviction(): Unit { totalEvictions += 1 }
    func addSizeDelta(d: Int64): Unit { totalSizeBytes += d }

    func reset(): Unit {
        l1Hits = 0
        l1Misses = 0
        l2Hits = 0
        l2Misses = 0
        totalSets = 0
        totalDeletes = 0
        totalEvictions = 0
        totalSizeBytes = 0
    }

    func resetTotalSize(): Unit { totalSizeBytes = 0 }

    /// 统计快照（JSON，对齐 Python to_dict）
    public func toJson(): JsonObject {
        let o = JsonObject()
        o.put("l1_hits", JsonInt(l1Hits))
        o.put("l1_misses", JsonInt(l1Misses))
        o.put("l2_hits", JsonInt(l2Hits))
        o.put("l2_misses", JsonInt(l2Misses))
        o.put("total_sets", JsonInt(totalSets))
        o.put("total_deletes", JsonInt(totalDeletes))
        o.put("total_evictions", JsonInt(totalEvictions))
        o.put("total_size_bytes", JsonInt(totalSizeBytes))
        return o
    }
}
