package ppc_config
import ppc_yaml.{YamlValue, mapGet}
import std.collection.ArrayList

/*
 * 点路径访问器（对齐 Python ConfigAccessor 的 "tts.concurrency" 风格）
 */

/// 按点路径取值；不存在返回 None
public func pathGet(cfg: YamlValue, path: String): ?YamlValue {
    var node = cfg
    let parts = path.split(".")
    for (i in 0..parts.size) {
        match (mapGet(node, parts[i])) {
            case Some(next) =>
                if (i == parts.size - 1) {
                    return Some(next)
                }
                node = next
            case None => return None
        }
    }
    return None
}

/// 按点路径设值（返回新树，不改输入；路径中间不存在时自动创建映射）
public func pathSet(cfg: YamlValue, path: String, value: YamlValue): YamlValue {
    let parts = path.split(".")
    return pathSetAt(cfg, parts, 0, value)
}

func pathSetAt(node: YamlValue, parts: Array<String>, idx: Int64, value: YamlValue): YamlValue {
    let key = parts[idx]
    var pairs = ArrayList<(String, YamlValue)>([])
    match (node) {
        case YamlValue.YMap(p) => pairs = p
        case _ => ()
    }
    if (idx == Int64(parts.size) - 1) {
        // 末段：替换或追加
        var replaced = false
        var out = ArrayList<(String, YamlValue)>([])
        for (p in pairs) {
            if (p[0] == key) {
                out.add((key, value))
                replaced = true
            } else {
                out.add(p)
            }
        }
        if (!replaced) {
            out.add((key, value))
        }
        return YamlValue.YMap(out)
    }
    // 中间段：递归
    var child: ?YamlValue = None
    for (p in pairs) {
        if (p[0] == key) {
            child = Some(p[1])
            break
        }
    }
    let childNode = match (child) {
        case Some(c) => c
        case None => YamlValue.YMap(ArrayList<(String, YamlValue)>())
    }
    let newChild = pathSetAt(childNode, parts, idx + 1, value)
    var out = ArrayList<(String, YamlValue)>([])
    var replaced = false
    for (p in pairs) {
        if (p[0] == key) {
            out.add((key, newChild))
            replaced = true
        } else {
            out.add(p)
        }
    }
    if (!replaced) {
        out.add((key, newChild))
    }
    return YamlValue.YMap(out)
}

// ---------------------------------------------------------------------------
// 类型化读取（带默认值；类型不符时回退默认——对齐 Python 运行时宽松行为）
// ---------------------------------------------------------------------------

public func readInt(cfg: YamlValue, path: String, dft: Int64): Int64 {
    match (pathGet(cfg, path)) {
        case Some(YamlValue.YInt(n)) => return n
        case Some(YamlValue.YFloat(x)) => return Int64(x)
        case Some(YamlValue.YStr(t)) =>
            match (parseI64Safe(t)) {
                case Some(n) => return n
                case None => return dft
            }
        case _ => return dft
    }
}

public func readFloat(cfg: YamlValue, path: String, dft: Float64): Float64 {
    match (pathGet(cfg, path)) {
        case Some(YamlValue.YFloat(x)) => return x
        case Some(YamlValue.YInt(n)) => return Float64(n)
        case _ => return dft
    }
}

public func readStr(cfg: YamlValue, path: String, dft: String): String {
    match (pathGet(cfg, path)) {
        case Some(YamlValue.YStr(x)) => return x
        case Some(YamlValue.YInt(n)) => return n.toString()
        case Some(YamlValue.YBool(x)) => return x.toString()
        case _ => return dft
    }
}

public func readBool(cfg: YamlValue, path: String, dft: Bool): Bool {
    match (pathGet(cfg, path)) {
        case Some(YamlValue.YBool(x)) => return x
        case Some(YamlValue.YStr(x)) =>
            if (x == "true" || x == "yes" || x == "1") {
                return true
            }
            if (x == "false" || x == "no" || x == "0") {
                return false
            }
            return dft
        case Some(YamlValue.YInt(n)) => return n != 0
        case _ => return dft
    }
}

public func readListStr(cfg: YamlValue, path: String, dft: Array<String>): Array<String> {
    match (pathGet(cfg, path)) {
        case Some(YamlValue.YSeq(items)) =>
            let out = ArrayList<String>([])
            for (it in items) {
                match (it) {
                    case YamlValue.YStr(x) => out.add(x)
                    case _ => ()
                }
            }
            return out.toArray()
        case _ => return dft
    }
}

func parseI64Safe(t: String): ?Int64 {
    if (t.isEmpty()) {
        return None
    }
    var v = 0
    for (r in t.toRuneArray()) {
        if (r < r'0' || r > r'9') {
            return None
        }
        v = v * 10 + Int64(UInt32(r) - UInt32(r'0'))
    }
    return Some(v)
}
