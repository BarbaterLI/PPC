package ppc_update

/*
 * 手动更新检查 —— 纯逻辑层（无网络、无 IO），可单测。
 *
 * 设计原则（对齐《仓库优化与更新体系融合方案》第 4 节）：
 *  - PPC 绝不自动下载、自动安装或自动执行任何更新；
 *  - 启动时仅向 GitHub Releases API 查询一次最新版本并给出手动升级指引；
 *  - 检查结果本地缓存（24h 节流），同一版本只提示一次；
 *  - 网络失败静默，绝不影响正常命令执行。
 *
 * 仓颉线只认 "-cj" 线 tag（如 v12.0.1-cj-pre2 / v12.0.1-cj），
 * Python 线 tag（如 v12.0.1）不参与仓颉线的比较。
 */

import std.collection.ArrayList
import stdx.encoding.json.JsonValue
import stdx.encoding.json.JsonKind

/// rune 安全截取：[start, end)（对齐 Python 切片语义；负数/越界自动收敛）
func subStr(s: String, start: Int64, end!: Int64 = -1): String {
    let ra = s.toRuneArray()
    var st = start
    if (st < 0) { st = 0 }
    var en = end
    if (en < 0 || en > Int64(ra.size)) { en = Int64(ra.size) }
    if (st >= en) { return "" }
    var sb = StringBuilder()
    for (i in st..en) {
        sb.append(ra[i])
    }
    return sb.toString()
}

/// 一条 Release 信息（仅取更新提示所需字段）
public struct ReleaseInfo {
    public let tag: String          // v12.0.1-cj-pre2
    public let url: String          // https://github.com/BarbaterLI/PPC/releases/tag/...
    public let prerelease: Bool     // 预发布标记（提示文案用）
    public let publishedAt: String  // ISO 时间（提示文案用）

    public init(tag: String, url: String, prerelease: Bool, publishedAt: String) {
        this.tag = tag
        this.url = url
        this.prerelease = prerelease
        this.publishedAt = publishedAt
    }
}

/// cj 线 tag 的比较键：(major, minor, patch, isFinal, preNum)
/// 正式版（v12.0.1-cj）大于同号预发布（v12.0.1-cj-pre9）；
/// 预发布之间按 preN 递增。
public struct CjTagKey {
    let major: Int64
    let minor: Int64
    let patch: Int64
    let isFinal: Bool   // true=正式版（无 -preN 后缀）
    let preNum: Int64   // 预发布序号（isFinal=true 时恒 0）

    init(major: Int64, minor: Int64, patch: Int64, isFinal: Bool, preNum: Int64) {
        this.major = major
        this.minor = minor
        this.patch = patch
        this.isFinal = isFinal
        this.preNum = preNum
    }
}

/// 解析形如 "v12.0.1-cj-pre2" / "v12.0.1-cj" 的 tag。
/// 非 cj 线（无 "-cj" 段）或格式非法 → None。
public func parseCjTag(tag: String): ?CjTagKey {
    var t = tag
    if (t.startsWith("v") || t.startsWith("V")) {
        t = subStr(t, 1)
    }
    // 只取 "-cj" 之前的主版本部分
    let idx = indexOfStr(t, "-cj")
    if (idx < 0) {
        return None
    }
    let verPart = subStr(t, 0, end: idx)                 // "12.0.1"
    let suffix = subStr(t, idx + 3)                      // "-pre2" 或 ""
    let nums = verPart.split(".")
    if (nums.size != 3) {
        return None
    }
    var maj = parseI64(nums[0])
    var min = parseI64(nums[1])
    var pat = parseI64(nums[2])
    if (maj < 0 || min < 0 || pat < 0) {
        return None
    }
    var isFinal = true
    var preNum = 0
    if (suffix.startsWith("-pre")) {
        let n = parseI64(subStr(suffix, 4))
        if (n < 0) {
            return None
        }
        isFinal = false
        preNum = n
    } else if (suffix != "") {
        return None // 未知后缀（-beta 等）不参与
    }
    return Some(CjTagKey(maj, min, pat, isFinal, preNum))
}

/// 比较两个 cj tag：返回 -1/0/1（a<b / a==b / a>b）
public func compareCjTags(a: String, b: String): Int64 {
    let ka = parseCjTag(a)
    let kb = parseCjTag(b)
    if (let Some(x) <- ka) {
        if (let Some(y) <- kb) {
            if (x.major != y.major) { return (x.major - y.major) / abs64(x.major - y.major) }
            if (x.minor != y.minor) { return (x.minor - y.minor) / abs64(x.minor - y.minor) }
            if (x.patch != y.patch) { return (x.patch - y.patch) / abs64(x.patch - y.patch) }
            // 同号：正式 > 预发布
            if (x.isFinal != y.isFinal) {
                if (x.isFinal) { return 1 } else { return -1 }
            }
            if (x.preNum != y.preNum) {
                if (x.preNum < y.preNum) { return -1 } else { return 1 }
            }
            return 0
        }
        return 1 // 合法 cj tag 优先于非法
    }
    if (let Some(_) <- kb) {
        return -1
    }
    return 0
}

/// 远端 tag 是否比本地新（严格大于）
public func isNewerTag(remote: String, local: String): Bool {
    return compareCjTags(remote, local) > 0
}

/*
 * 从 GitHub Releases API 响应（JSON 数组文本）提取最新的 cj 线 Release。
 * API 返回按创建时间倒序，故取第一个 tag 含 "-cj" 的条目。
 * 任何解析失败 → None。
 */
public func latestCjReleaseFromJson(text: String): ?ReleaseInfo {
    try {
        let root = JsonValue.fromStr(text)
        match (root.kind()) {
            case JsonKind.JsArray =>
                let arr = root.asArray()
                for (i in 0..arr.size()) {
                    match (arr.get(i)) {
                        case Some(item) =>
                            match (item.kind()) {
                                case JsonKind.JsObject =>
                                    let obj = item.asObject()
                                    var tag = ""
                                    var url = ""
                                    var pre = false
                                    var pub = ""
                                    match (obj.get("tag_name")) {
                                        case Some(v) => tag = v.asString().getValue()
                                        case None => ()
                                    }
                                    match (obj.get("html_url")) {
                                        case Some(v) => url = v.asString().getValue()
                                        case None => ()
                                    }
                                    match (obj.get("prerelease")) {
                                        case Some(v) => pre = v.asBool().getValue()
                                        case None => ()
                                    }
                                    match (obj.get("published_at")) {
                                        case Some(v) => pub = v.asString().getValue()
                                        case None => ()
                                    }
                                    if (tag.contains("-cj") && tag.size > 3 && url != "") {
                                        return Some(ReleaseInfo(tag, url, pre, pub))
                                    }
                                case _ => ()
                            }
                        case None => ()
                    }
                }
                return None
            case _ => return None
        }
    } catch (e: Exception) {
        return None
    }
}

// ---------- 小工具（避免对 std.convert 的依赖差异） ----------

func indexOfStr(haystack: String, needle: String): Int64 {
    let h = haystack.toRuneArray()
    let n = needle.toRuneArray()
    if (n.size == 0 || h.size < n.size) {
        return -1
    }
    var i = 0
    while (i + n.size <= h.size) {
        var hit = true
        for (j in 0..n.size) {
            if (h[i + j] != n[j]) {
                hit = false
                break
            }
        }
        if (hit) {
            return i
        }
        i += 1
    }
    return -1
}

func parseI64(s: String): Int64 {
    if (s == "") {
        return -1
    }
    var v: Int64 = 0
    for (r in s.toRuneArray()) {
        let c = UInt32(r)
        if (c < 0x30u32 || c > 0x39u32) {
            return -1
        }
        v = v * 10 + Int64(c - 0x30u32)
    }
    return v
}

func abs64(v: Int64): Int64 {
    if (v < 0) {
        return -v
    }
    return v
}
