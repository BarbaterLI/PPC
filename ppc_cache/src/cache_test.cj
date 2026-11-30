package ppc_cache

/*
 * ppc_cache 单元测试（对齐 Python tests/unit/cache 的关键行为）。
 * 覆盖：LRU 淘汰顺序、容量记账、缓存 None 与未命中区分、TTL 过期、
 * 磁盘往返与元数据持久化、L2 驱逐、多级协调（L2 回填 L1）、
 * CBytes 跳过 L2、失效模式/依赖、统计计数、更新键不被自身驱逐。
 */

import std.collection.ArrayList
import std.fs.{File, exists, Directory}
import std.unittest.*
import std.unittest.testmacro

func testDir(name: String): String {
    // Directory.create 对已存在目录抛异常 → 用时间戳后缀保证每次全新（测试幂等）
    let dir = "./testdata/tmp-cache/${name}-${nowMsCache()}"
    if (!exists(dir)) {
        Directory.create(dir, recursive: true)
    }
    return dir
}

func assertC(cond: Bool, msg: String): Unit {
    if (!cond) {
        throw IllegalArgumentException("断言失败: ${msg}")
    }
}

// ---------------- MemoryCache ----------------

@Test
func testMemBasicGetSet() {
    let c = MemoryCache(maxSizeMb: 1, defaultTtlSec: 60.0)
    assertC(c.set("k1", cvStr("v1")), "set k1")
    match (c.get("k1")) {
        case Some(CStr(s)) => assertC(s == "v1", "值一致")
        case _ => assertC(false, "应命中")
    }
    assertC(c.contains("k1"), "contains")
    assertC(!c.contains("nope"), "不含未知键")
}

@Test
func testMemCachedNoneVsMiss() {
    // 缓存 null 与未命中的区分（Python _MISSING 语义）
    let c = MemoryCache(maxSizeMb: 1, defaultTtlSec: 60.0)
    assertC(c.set("n", cvNone()), "set null")
    match (c.get("n")) {
        case Some(CNone) => ()
        case _ => assertC(false, "应命中且为 CNone")
    }
    match (c.get("absent")) {
        case None => ()
        case Some(_) => assertC(false, "未命中应返回 None")
    }
}

@Test
func testMemEvictionReal() {
    // 真实 LRU：maxSize 1MB，写入 2MB 数据分 4 条 → 至少淘汰
    let c = MemoryCache(maxSizeMb: 1, defaultTtlSec: 60.0)
    let chunk = Array<UInt8>(400 * 1024, repeat: 0x62u8) // 每条约 409KB
    assertC(c.set("a", cvBytes(chunk)), "set a")
    sleep(Duration.millisecond * 2)
    assertC(c.set("b", cvBytes(chunk)), "set b")
    // 访问 a → a 变 MRU
    let _ = c.get("a")
    assertC(c.set("c", cvBytes(chunk)), "set c") // 淘汰 b（LRU 头）
    assertC(c.get("b").isNone(), "b 应被淘汰")
    assertC(c.get("a").isSome(), "a 应保留")
    assertC(c.get("c").isSome(), "c 应保留")
    let st = c.stats()
    assertC(st.evictions >= 1, "至少 1 次淘汰")
}

@Test
func testMemUpdateKeyNotEvictedByItself() {
    // Python 修复点：更新 LRU 头部的键时不能把自己弹掉
    let c = MemoryCache(maxSizeMb: 1, defaultTtlSec: 60.0)
    let chunk = Array<UInt8>(600 * 1024, repeat: 0x63u8)
    assertC(c.set("k", cvBytes(chunk)), "首次写入")
    sleep(Duration.millisecond * 2)
    // 写第二条 → k 成 LRU 头
    assertC(c.set("m", cvBytes(chunk)), "第二条")
    // 更新 k 为更大的值：先把 k 移到 MRU 再驱逐 → m 被淘汰，k 更新成功
    let bigger = Array<UInt8>(700 * 1024, repeat: 0x64u8)
    assertC(c.set("k", cvBytes(bigger)), "更新 k 不应失败")
    match (c.get("k")) {
        case Some(CBytes(b)) => assertC(b.size == 700 * 1024, "更新后的尺寸")
        case _ => assertC(false, "k 应存在")
    }
}

@Test
func testMemTtlExpiry() {
    let c = MemoryCache(maxSizeMb: 1, defaultTtlSec: 60.0)
    assertC(c.set("t", cvInt(1), ttlMs: Some(80)), "短 TTL 写入")
    assertC(c.get("t").isSome(), "立即读应命中")
    sleep(Duration.millisecond * 200)
    assertC(c.get("t").isNone(), "过期后未命中")
    assertC(!c.contains("t"), "过期后 contains 为假")
    // TTL=0 → 永不过期
    assertC(c.set("p", cvInt(2), ttlMs: Some(0)), "永久写入")
    sleep(Duration.millisecond * 50)
    assertC(c.get("p").isSome(), "TTL=0 不过期")
}

@Test
func testMemStatsAndClear() {
    let c = MemoryCache(maxSizeMb: 1, defaultTtlSec: 60.0)
    let _ = c.get("miss") // 1 miss
    assertC(c.set("s", cvStr("v")), "set")
    let _ = c.get("s") // 1 hit
    let st = c.stats()
    assertC(st.hits == 1, "hits=1")
    assertC(st.misses == 1, "misses=1")
    assertC(st.sets == 1, "sets=1")
    c.clear()
    assertC(c.get("s").isNone(), "清空后未命中")
    assertC(c.stats().entriesCount == 0, "条目清零")
}

// ---------------- DiskCache ----------------

@Test
func testDiskRoundTrip() {
    let dir = testDir("roundtrip")
    let c = DiskCache(dir, maxSizeMb: 1)
    let data = "你好，磁盘缓存".toArray()
    assertC(c.set("k1", data), "写入")
    match (c.get("k1")) {
        case Some(b) => assertC(b.size == data.size, "尺寸一致")
        case None => assertC(false, "应命中")
    }
    assertC(c.delete("k1"), "删除")
    assertC(c.get("k1").isNone(), "删除后未命中")
}

@Test
func testDiskMetadataPersistence() {
    let dir = testDir("persist")
    let c1 = DiskCache(dir, maxSizeMb: 1)
    assertC(c1.set("a", "value-a".toArray()), "写 a")
    assertC(c1.set("b", "value-b".toArray(), ttlMs: Some(0)), "写 b 永久")
    c1.flushMetadata()
    // 新实例：元数据应恢复
    let c2 = DiskCache(dir, maxSizeMb: 1)
    assertC(c2.keys().size == 2, "恢复 2 条，实际 ${c2.keys().size}")
    match (c2.get("a")) {
        case Some(b) => assertC(String.fromUtf8(b) == "value-a", "值往返")
        case None => assertC(false, "a 应命中")
    }
}

@Test
func testDiskEvictionOldestAccess() {
    // 按 lastAccess 淘汰最旧
    let dir = testDir("evict")
    let c = DiskCache(dir, maxSizeMb: 1)
    let chunk = Array<UInt8>(400 * 1024, repeat: 0x65u8)
    assertC(c.set("old", chunk), "写 old")
    sleep(Duration.millisecond * 30)
    assertC(c.set("new", chunk), "写 new")
    sleep(Duration.millisecond * 30)
    // 访问 old 使其 lastAccess 更新 → new 变最旧
    let _ = c.get("old")
    sleep(Duration.millisecond * 30)
    assertC(c.set("x", chunk), "写 x 触发淘汰")
    assertC(c.get("new").isNone(), "new（最旧）应被淘汰")
    assertC(c.get("old").isSome(), "old 保留")
}

@Test
func testDiskExpired() {
    let dir = testDir("expired")
    let c = DiskCache(dir, maxSizeMb: 1)
    assertC(c.set("e", "v".toArray(), ttlMs: Some(80)), "短 TTL")
    assertC(c.get("e").isSome(), "立即命中")
    sleep(Duration.millisecond * 200)
    assertC(c.get("e").isNone(), "过期未命中（get 顺带剔除）")
    // 第二条：不经 get，直接由 cleanupExpired 清理
    assertC(c.set("f", "v".toArray(), ttlMs: Some(80)), "短 TTL 2")
    sleep(Duration.millisecond * 200)
    let cleaned = c.cleanupExpired()
    assertC(cleaned == 1, "清理 1 条，实际 ${cleaned}")
}

// ---------------- 多级协调 ----------------

@Test
func testMultiLevelBackfill() {
    let dir = testDir("backfill")
    let c = MultiLevelCache(l2CacheDir: dir, cleanupIntervalSec: 3600.0)
    assertC(c.set("k", cvStr("multi")), "双写")
    // 删 L1 → L2 命中并回填
    c.l1.delete("k")
    match (c.get("k")) {
        case Some(CStr(s)) => assertC(s == "multi", "L2 回读")
        case _ => assertC(false, "应从 L2 命中")
    }
    // 回填后 L1 应命中
    match (c.l1.get("k")) {
        case Some(_) => ()
        case None => assertC(false, "L2 命中后应回填 L1")
    }
}

@Test
func testMultiLevelBytesSkipL2() {
    // CBytes 无法无损 JSON 化 → 仅写 L1，且同键旧 L2 条目被删除（防陈旧回读）
    let dir = testDir("bytesskip")
    let c = MultiLevelCache(l2CacheDir: dir, cleanupIntervalSec: 3600.0)
    assertC(c.set("k", cvStr("先写字符串")), "先写 L2 可存的形式")
    assertC(c.set("k", cvBytes("raw".toArray())), "改写为字节")
    assertC(c.l2.get("k").isNone(), "L2 中同键条目应被删除")
    // L1 仍是字节
    match (c.get("k")) {
        case Some(CBytes(_)) => ()
        case _ => assertC(false, "L1 应保留字节值")
    }
}

@Test
func testMultiLevelStats() {
    let dir = testDir("stats")
    let c = MultiLevelCache(l2CacheDir: dir, cleanupIntervalSec: 3600.0)
    let _ = c.get("none") // L1 miss + L2 miss
    assertC(c.set("s", cvInt(7)), "set")
    let _ = c.get("s") // L1 命中
    c.l1.delete("s")
    let _ = c.get("s") // L1 miss + L2 命中
    let st = c.getStats()
    let s = st.toString()
    assertC(s.contains("l1_hits"), "统计含 l1_hits")
}

@Test
func testInvalidatorPatternAndDeps() {
    let dir = testDir("invalid")
    let c = MultiLevelCache(l2CacheDir: dir, cleanupIntervalSec: 3600.0)
    assertC(c.set("tts:seg:1", cvInt(1)), "set 1")
    assertC(c.set("tts:seg:2", cvInt(2)), "set 2")
    assertC(c.set("other:x", cvInt(3)), "set other")
    let n = c.invalidate("tts:seg:*")
    assertC(n == 2, "模式失效 2 条，实际 ${n}")
    assertC(c.get("other:x").isSome(), "other 不受影响")

    // 依赖失效
    assertC(c.set("src", cvInt(10)), "set src")
    assertC(c.set("dep1", cvInt(11)), "set dep1")
    c.registerDependency("src", "dep1")
    let inv = CacheInvalidator()
    inv.registerDependency("src", "dep2")
    let dependents = inv.getDependents("src")
    assertC(dependents.contains("dep2"), "依赖登记")
    let affected = inv.invalidateOnChange("src")
    assertC(affected.size == 1, "受影响 1 个")
}

@Test
func testCleanupThreadLifecycle() {
    let dir = testDir("cleanup")
    let c = MultiLevelCache(l2CacheDir: dir, cleanupIntervalSec: 0.2) // 200ms 周期
    c.startCleanupThread()
    assertC(c.set("t", cvStr("v"), ttlMs: Some(50)), "短 TTL")
    sleep(Duration.millisecond * 700) // 等待清理周期
    c.stopCleanupThread()
    assertC(c.l1.get("t").isNone(), "过期条目应被后台清理")
}

@Test
func testGlobalInstance() {
    let c1 = getCache()
    assertC(c1.set("singleton-key", cvStr("v")), "写入全局实例")
    let c2 = getCache()
    // 类无 == 运算符：用可观察状态验证同一实例
    match (c2.l1.get("singleton-key")) {
        case Some(_) => ()
        case None => assertC(false, "第二次 getCache 应看到同一实例的数据")
    }
    resetCache()
    let c3 = getCache()
    match (c3.l1.get("singleton-key")) {
        case Some(_) => assertC(false, "重置后应为新实例")
        case None => ()
    }
    resetCache()
}

@Test
func testGlobMatch() {
    assertC(globMatch("tts:*", "tts:seg:1"), "前缀通配")
    assertC(globMatch("*", "anything"), "全匹配")
    assertC(!globMatch("tts:*", "other:x"), "不匹配")
    assertC(globMatch("a?c", "abc"), "单字符")
    assertC(!globMatch("a?c", "abbc"), "单字符不跨")
    assertC(globMatch("a*b*c", "aXXbYYc"), "多段通配")
}

@Test
func testDeepSizeAndJson() {
    let v = CList(ArrayList<CacheValue>([cvStr("hello"), cvInt(42)]))
    let sz = deepSize(v)
    assertC(sz > 56, "列表尺寸 > 基座")
    // JSON 往返
    match (cacheValueToJson(v)) {
        case Some(j) =>
            let back = jsonToCacheValue(j)
            match (back) {
                case CList(items) =>
                    assertC(items.size == 2, "列表长度")
                    match (items[1]) {
                        case CInt(n) => assertC(n == 42, "整数往返")
                        case _ => assertC(false, "类型")
                    }
                case _ => assertC(false, "应还原为列表")
            }
        case None => assertC(false, "列表可 JSON 化")
    }
    // CBytes 不可 JSON 化
    assertC(cacheValueToJson(cvBytes("x".toArray())).isNone(), "字节返回 None")
}
