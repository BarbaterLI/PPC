package ppc_cache

/*
 * 缓存公共类型（对齐 Python: src/cache/common.py）。
 *
 * Python 用 Any 存缓存值、用 _MISSING 哨兵区分「未命中」与「缓存了 None」；
 * 仓颉用封闭的 CacheValue 值类型 + Option 天然表达该区分：
 *   get() 返回 None        → 未命中 / 已过期
 *   get() 返回 Some(CNone) → 命中，且缓存值就是 null
 */

import std.collection.ArrayList
import stdx.encoding.json.JsonValue
import stdx.encoding.json.JsonObject
import stdx.encoding.json.JsonArray
import stdx.encoding.json.JsonString
import stdx.encoding.json.JsonInt
import stdx.encoding.json.JsonFloat
import stdx.encoding.json.JsonBool
import stdx.encoding.json.JsonNull
import stdx.encoding.json.JsonKind

/// 缓存层级（对齐 Python CacheLevel；L3_REMOTE 预留，当前未实现）
public enum CacheLevel {
    | L1Memory
    | L2Disk

    public func name(): String {
        match (this) {
            case L1Memory => "l1_memory"
            case L2Disk => "l2_disk"
        }
    }
}

/// 缓存值（封闭类型，替代 Python 的 Any）
public enum CacheValue {
    | CNone
    | CBool(Bool)
    | CInt(Int64)
    | CFloat(Float64)
    | CStr(String)
    | CBytes(Array<UInt8>)
    | CList(ArrayList<CacheValue>)
    | CMap(ArrayList<(String, CacheValue)>)
}

/// 便捷构造
public func cvStr(s: String): CacheValue { CStr(s) }
public func cvInt(n: Int64): CacheValue { CInt(n) }
public func cvBool(b: Bool): CacheValue { CBool(b) }
public func cvFloat(f: Float64): CacheValue { CFloat(f) }
public func cvBytes(b: Array<UInt8>): CacheValue { CBytes(b) }
public func cvNone(): CacheValue { CNone }

/// 取字符串值（类型不符返回 None）
public func cvAsStr(v: CacheValue): ?String {
    match (v) {
        case CStr(s) => Some(s)
        case _ => None
    }
}

/// 取整数值（类型不符返回 None）
public func cvAsInt(v: CacheValue): ?Int64 {
    match (v) {
        case CInt(n) => Some(n)
        case _ => None
    }
}

/// 取字节值（类型不符返回 None）
public func cvAsBytes(v: CacheValue): ?Array<UInt8> {
    match (v) {
        case CBytes(b) => Some(b)
        case _ => None
    }
}

/// 深度递归估算值大小（对齐 Python _estimate_size 的深度优先遍历；
/// 尺寸常量按 CPython 3.x x86_64 的 sys.getsizeof 量级近似，仅用于容量配额）
public func deepSize(v: CacheValue): Int64 {
    deepSizeInner(v, 0)
}

private let DEEP_SIZE_MAX_DEPTH = 50

private func deepSizeInner(v: CacheValue, depth: Int64): Int64 {
    if (depth > DEEP_SIZE_MAX_DEPTH) {
        return 1024
    }
    match (v) {
        case CNone => 16
        case CBool(_) => 28
        case CInt(_) => 32
        case CFloat(_) => 32
        case CStr(s) => 49 + s.toArray().size
        case CBytes(b) => 33 + b.size
        case CList(items) =>
            var total = 56
            for (i in 0..items.size) {
                total += deepSizeInner(items[i], depth + 1)
            }
            total
        case CMap(pairs) =>
            var total = 64
            for (p in pairs) {
                total += 49 + p[0].toArray().size
                total += deepSizeInner(p[1], depth + 1)
            }
            total
    }
}

/// 编码为 JSON（L2 落盘用）。CBytes 无法无损往返 → 返回 None，
/// 调用方跳过 L2 写入（对齐 Python S4：不静默降级为字符串）
public func cacheValueToJson(v: CacheValue): ?JsonValue {
    match (v) {
        case CNone => Some(JsonNull())
        case CBool(b) => Some(JsonBool(b))
        case CInt(n) => Some(JsonInt(n))
        case CFloat(f) => Some(JsonFloat(f))
        case CStr(s) => Some(JsonString(s))
        case CBytes(_) => None
        case CList(items) =>
            let arr = JsonArray()
            for (i in 0..items.size) {
                match (cacheValueToJson(items[i])) {
                    case Some(j) => arr.add(j)
                    case None => return None
                }
            }
            Some(arr)
        case CMap(pairs) =>
            let obj = JsonObject()
            for (p in pairs) {
                match (cacheValueToJson(p[1])) {
                    case Some(j) => obj.put(p[0], j)
                    case None => return None
                }
            }
            Some(obj)
    }
}

/// 从 JSON 还原（cacheValueToJson 的逆）
public func jsonToCacheValue(j: JsonValue): CacheValue {
    match (j.kind()) {
        case JsonKind.JsNull => CNone
        case JsonKind.JsBool => CBool(j.asBool().getValue())
        case JsonKind.JsInt => CInt(j.asInt().getValue())
        case JsonKind.JsFloat => CFloat(j.asFloat().getValue())
        case JsonKind.JsString => CStr(j.asString().getValue())
        case JsonKind.JsArray =>
            let arr = j.asArray()
            let out = ArrayList<CacheValue>()
            for (i in 0..arr.size()) {
                match (arr.get(i)) {
                    case Some(item) => out.add(jsonToCacheValue(item))
                    case None => ()
                }
            }
            CList(out)
        case JsonKind.JsObject =>
            let obj = j.asObject()
            let out = ArrayList<(String, CacheValue)>()
            let fields = obj.getFields()
            for ((k, vj) in fields) {
                out.add((k, jsonToCacheValue(vj)))
            }
            CMap(out)
        case _ => CNone
    }
}
