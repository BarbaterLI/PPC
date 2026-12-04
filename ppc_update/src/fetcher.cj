package ppc_update

/*
 * 手动更新检查 —— 网络层与缓存层。
 *
 *  - fetchLatestCjRelease：GET Releases API（线程 + 轮询超时保护，绝不阻塞超过 timeoutMs）；
 *  - update-check 缓存：<项目根>/.cache/update-check.json，记录上次检查时间与已提示版本，
 *    实现「24h 至多查一次网络、同一版本至多提示一次」。
 */

import std.collection.ArrayList
import std.fs.File
import std.fs.exists
import std.fs.Directory
import std.fs.remove
import std.sync.AtomicInt64
import std.time.DateTime
import stdx.encoding.json.JsonValue
import stdx.encoding.json.JsonKind
import stdx.net.http.ClientBuilder
import stdx.net.tls.TlsClientConfig
import ppc_utils.getProjectRoot
import ppc_utils.joinPath
import ppc_utils.parentDir
import ppc_utils.ensureDirectory

/// Releases API（per_page=20 覆盖近段全部发布，含 prerelease）
public const RELEASES_API: String = "https://api.github.com/repos/BarbaterLI/PPC/releases?per_page=20"

/// 单次网络检查的硬超时（毫秒）：超时即放弃本次检查（静默）
public const FETCH_TIMEOUT_MS: Int64 = 4000

/// 两次网络检查的最小间隔：24 小时
public const CHECK_INTERVAL_MS: Int64 = 24 * 3600 * 1000

/// 更新检查缓存条目
public struct UpdateCache {
    public var lastCheckMs: Int64    // 上次网络检查时间（epoch ms）
    public var latestTag: String     // 上次已知的最新 cj tag（""=未知）
    public var latestUrl: String     // 对应 Release 页
    public var notifiedTag: String   // 已提示过的 tag（""=从未提示）

    public init(lastCheckMs: Int64, latestTag: String, latestUrl: String, notifiedTag: String) {
        this.lastCheckMs = lastCheckMs
        this.latestTag = latestTag
        this.latestUrl = latestUrl
        this.notifiedTag = notifiedTag
    }

    /// 空缓存（从未检查）
    public static func empty(): UpdateCache {
        return UpdateCache(0, "", "", "")
    }
}

func cacheFilePath(): String {
    return joinPath(joinPath(getProjectRoot(), ".cache"), "update-check.json")
}

func nowMs(): Int64 {
    return DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()
}

/// 读取更新检查缓存（文件缺失/损坏 → 空缓存）
public func readUpdateCache(path!: String = ""): UpdateCache {
    var p = path
    if (p == "") {
        p = cacheFilePath()
    }
    try {
        if (!exists(p)) {
            return UpdateCache.empty()
        }
        let bytes = File.readFrom(p)
        let text = String.fromUtf8(bytes)
        let root = JsonValue.fromStr(text)
        match (root.kind()) {
            case JsonKind.JsObject =>
                let obj = root.asObject()
                var c = UpdateCache.empty()
                match (obj.get("lastCheckMs")) {
                    case Some(v) => c.lastCheckMs = v.asInt().getValue()
                    case None => ()
                }
                match (obj.get("latestTag")) {
                    case Some(v) => c.latestTag = v.asString().getValue()
                    case None => ()
                }
                match (obj.get("latestUrl")) {
                    case Some(v) => c.latestUrl = v.asString().getValue()
                    case None => ()
                }
                match (obj.get("notifiedTag")) {
                    case Some(v) => c.notifiedTag = v.asString().getValue()
                    case None => ()
                }
                return c
            case _ => return UpdateCache.empty()
        }
    } catch (e: Exception) {
        return UpdateCache.empty()
    }
}

/// 写入更新检查缓存（失败静默——缓存不可用不影响功能）
public func writeUpdateCache(c: UpdateCache, path!: String = ""): Unit {
    var p = path
    if (p == "") {
        p = cacheFilePath()
    }
    try {
        let sb = StringBuilder()
        sb.append("{\"lastCheckMs\":${c.lastCheckMs}")
        sb.append(",\"latestTag\":${jsonStr(c.latestTag)}")
        sb.append(",\"latestUrl\":${jsonStr(c.latestUrl)}")
        sb.append(",\"notifiedTag\":${jsonStr(c.notifiedTag)}")
        sb.append("}")
        if (let Some(dir) <- parentOf(p)) {
            ensureDirectory(dir)
        }
        try {
            if (exists(p)) {
                remove(p, recursive: true)   // File.create 不会覆盖已有文件，先删
            }
        } catch (_: Exception) {
            // 删除失败交出异常给外层静默
        }
        let f = File.create(p)
        try {
            f.write(sb.toString().toArray())
        } finally {
            f.close()
        }
    } catch (e: Exception) {
        // 静默：缓存写入失败不报错
    }
}

func parentOf(p: String): ?String {
    let d = parentDir(p)
    if (d == "" || d == p) {
        return None
    }
    return Some(d)
}

func jsonStr(s: String): String {
    var sb = StringBuilder()
    sb.append("\"")
    for (r in s.toRuneArray()) {
        if (r == r'\"') {
            sb.append("\\\"")
        } else if (r == r'\\') {
            sb.append("\\\\")
        } else if (UInt32(r) < 0x20u32) {
            sb.append(" ")
        } else {
            sb.append(r)
        }
    }
    sb.append("\"")
    return sb.toString()
}

// ---------- 网络 ----------

/// 带硬超时的 HTTP GET（线程 + 轮询；超时/失败 → None）
func httpGetWithTimeout(url: String, timeoutMs: Int64): ?String {
    let done = AtomicInt64(0)                 // 0=进行中 1=成功 2=失败
    let slot = ArrayList<String>(1)            // 结果槽（引用语义，跨线程可见）
    slot.add("")
    let ua = "ppc-cangjie-update-check"
    let fut = spawn {
        try {
            let client = ClientBuilder().tlsConfig(TlsClientConfig()).build()
            try {
                let resp = client.get(url)
                if ("${resp.status}" == "200") {
                    let buf = ArrayList<UInt8>()
                    let chunk = Array<UInt8>(4096, repeat: 0u8)
                    while (true) {
                        let n = resp.body.read(chunk)
                        if (n <= 0) {
                            break
                        }
                        for (i in 0..n) {
                            buf.add(chunk[i])
                        }
                    }
                    slot[0] = String.fromUtf8(Array<UInt8>(buf.size, { i => buf[i] }))
                    done.store(1)
                } else {
                    done.store(2)
                }
            } finally {
                client.close()
            }
        } catch (e: Exception) {
            done.store(2)
        }
    }
    let start = nowMs()
    while (done.load() == 0) {
        if (nowMs() - start > timeoutMs) {
            return None // 超时：放弃（后台线程自然结束后被回收）
        }
        sleep(Duration.millisecond * 100)
    }
    if (done.load() == 1) {
        return Some(slot[0])
    }
    return None
}

/// 拉取最新的 cj 线 Release（网络失败/超时 → None）
public func fetchLatestCjRelease(): ?ReleaseInfo {
    match (httpGetWithTimeout(RELEASES_API, FETCH_TIMEOUT_MS)) {
        case Some(text) => latestCjReleaseFromJson(text)
        case None => None
    }
}

/// 距上次网络检查是否已超过节流间隔
public func shouldCheckNow(c: UpdateCache, nowMs!: Int64 = nowMs()): Bool {
    return nowMs - c.lastCheckMs >= CHECK_INTERVAL_MS
}
