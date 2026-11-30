package ppc_utils
import std.collection.ArrayList
import ppc_yaml.YamlValue

/*
 * 深合并 / 缺失键补全 —— 对齐 Python src/utils/core.py 的 deep_merge / fill_missing。
 * Python 作用于 dict；仓颉版作用于 ppc_yaml.YamlValue 的 YMap（保序映射）。
 */

/// 递归合并：override 优先。双方均为映射的键递归合并；其余（含序列）直接替换。
/// 返回新值，不修改输入。
public func deepMerge(base: YamlValue, override: YamlValue): YamlValue {
    let baseMap = toMap(base)
    let overrideMap = toMap(override)
    if (overrideMap.isEmpty()) {
        return YMap(baseMap)
    }
    var result = ArrayList<(String, YamlValue)>([])
    for (p in baseMap) { let (k, v) = p
        match (mapLookup(overrideMap, k)) {
            case Some(ov) =>
                if (isMap(v) && isMap(ov)) {
                    result.add((k, deepMerge(v, ov)))
                } else {
                    result.add((k, ov))
                }
            case None =>
                result.add((k, v))
        }
    }
    for (p in overrideMap) { let (k, v) = p
        if (mapLookup(result, k).isNone()) {
            result.add((k, v))
        }
    }
    return YMap(result)
}

/// 把 source 中 target 任意深度缺失的键补进 target（返回新值，不改输入）。
/// target 已存在的键保持原值。
public func fillMissing(target: YamlValue, source: YamlValue): YamlValue {
    let targetMap = toMap(target)
    let sourceMap = toMap(source)
    var result = ArrayList<(String, YamlValue)>([])
    for (p in targetMap) { let (k, v) = p
        match (mapLookup(sourceMap, k)) {
            case Some(sv) =>
                if (isMap(v) && isMap(sv)) {
                    result.add((k, fillMissing(v, sv)))
                } else {
                    result.add((k, v))
                }
            case None =>
                result.add((k, v))
        }
    }
    for (p in sourceMap) { let (k, v) = p
        if (mapLookup(result, k).isNone()) {
            result.add((k, v))
        }
    }
    return YMap(result)
}

func toMap(v: YamlValue): ArrayList<(String, YamlValue)> {
    match (v) {
        case YMap(m) => return m
        case _ => return ArrayList<(String, YamlValue)>([])
    }
}

func isMap(v: YamlValue): Bool {
    match (v) {
        case YMap(_) => return true
        case _ => return false
    }
}

func mapLookup(m: ArrayList<(String, YamlValue)>, key: String): ?YamlValue {
    for (p in m) { let (k, v) = p
        if (k == key) {
            return Some(v)
        }
    }
    return None
}
