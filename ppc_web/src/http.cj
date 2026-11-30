package ppc_web

/*
 * HTTP 服务（M4 / T4.4）。
 *
 * 对齐 Python: src/web/（Flask 后端的核心契约）。
 *  - HttpRequest/HttpResponse：HTTP/1.1 精简解析与构造
 *  - RouteTable：方法+路径 → 处理器（精确匹配）
 *  - HttpServer：accept 循环 + spawn 线程分发（并发）
 *  - Bearer Token 鉴权（非回环监听必填——对齐 --api-token 语义）
 *  - 令牌桶限流（复用 ppc_reliability.TokenBucketRateLimiter）
 *  - SSE：text/event-stream 长连接推送（任务事件）
 * 静态资源：内嵌 API 优先；磁盘目录可挂载（serveStatic）。
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.net.IPSocketAddress
import std.net.TcpServerSocket
import std.net.TcpSocket
import std.sync.ReentrantMutex
import std.convert.Parsable
import ppc_reliability.TokenBucketRateLimiter

// ============================ HTTP 结构 ============================

public struct HttpRequest {
    public let method: String
    public let path: String
    public let headers: HashMap<String, String> // 小写键
    public let body: Array<UInt8>

    public init(method: String, path: String, headers: HashMap<String, String>, body: Array<UInt8>) {
        this.method = method
        this.path = path
        this.headers = headers
        this.body = body
    }

    public func header(name: String): Option<String> {
        match (headers.get(name.toLowerCaseAsciiWeb())) {
            case Some(v) => Some(v)
            case None => None
        }
    }

    public func bodyText(): String {
        String.fromUtf8(body)
    }

    // Bearer token（Authorization: Bearer xxx）
    public func bearerToken(): Option<String> {
        match (header("authorization")) {
            case Some(v) =>
                if (v.startsWith("Bearer ")) {
                    return Some(v[7..v.size])
                }
                return None
            case None => return None
        }
    }
}

public struct HttpResponse {
    public var status: Int64 = 200
    public var contentType: String = "application/json"
    public var body: Array<UInt8> = Array<UInt8>(0, { _ => 0u8 })
    public var extraHeaders: ArrayList<(String, String)> = ArrayList<(String, String)>()

    public init() {}

    public static func json(status: Int64, text: String): HttpResponse {
        var r = HttpResponse()
        r.status = status
        r.contentType = "application/json"
        r.body = text.toArray()
        r
    }

    public static func text(status: Int64, text: String): HttpResponse {
        var r = HttpResponse()
        r.status = status
        r.contentType = "text/plain; charset=utf-8"
        r.body = text.toArray()
        r
    }

    public static func notFound(): HttpResponse {
        json(404, "{\"error\":\"not found\"}")
    }

    public static func unauthorized(): HttpResponse {
        json(401, "{\"error\":\"unauthorized\"}")
    }

    public static func tooManyRequests(): HttpResponse {
        json(429, "{\"error\":\"rate limited\"}")
    }
}

func statusText(code: Int64): String {
    match (code) {
        case 200 => "OK"
        case 201 => "Created"
        case 202 => "Accepted"
        case 204 => "No Content"
        case 400 => "Bad Request"
        case 401 => "Unauthorized"
        case 403 => "Forbidden"
        case 404 => "Not Found"
        case 405 => "Method Not Allowed"
        case 429 => "Too Many Requests"
        case 500 => "Internal Server Error"
        case _ => "Status"
    }
}

extend String {
    func toLowerCaseAsciiWeb(): String {
        let sb = StringBuilder()
        for (r in this.toRuneArray()) {
            let c = UInt32(r)
            if (c >= 0x41u32 && c <= 0x5Au32) {
                sb.append(Rune(c + 0x20u32))
            } else {
                sb.append(r)
            }
        }
        sb.toString()
    }
}

// ============================ 路由 ============================

public type Handler = (HttpRequest) -> HttpResponse

class RouteTable {
    private let mtx = ReentrantMutex()
    private let routes = ArrayList<(String, String, Handler)>() // (method, path, handler)

    public func add(method: String, path: String, h: Handler): Unit {
        synchronized(mtx) {
            routes.add((method, path, h))
        }
    }

    public func lookup(method: String, path: String): Option<Handler> {
        synchronized(mtx) {
            // 方法+路径精确
            for ((m, p, h) in routes) {
                if (m == method && p == path) {
                    return Some(h)
                }
            }
            // 路径存在但方法不同 → 405（返回 None 由调用方区分？简化：仅精确匹配）
            None
        }
    }

    public func pathExists(path: String): Bool {
        synchronized(mtx) {
            for ((_, p, _) in routes) {
                if (p == path) {
                    return true
                }
            }
            false
        }
    }
}

// ============================ SSE 事件总线 ============================

/*
 * 事件中心：任务事件广播（SSE 订阅者各自拉取）。
 * publish 线程安全；订阅者带 256 深度缓冲（满则丢弃——慢消费者不阻塞发布）。
 */
public class EventSubscriber {
    private let mtx = ReentrantMutex()
    private var buffer = ArrayList<String>()
    public let id: Int64

    init(id: Int64) {
        this.id = id
    }

    public func offer(event: String): Unit {
        synchronized(mtx) {
            if (buffer.size < 256) {
                buffer.add(event)
            }
        }
    }

    // 取走全部积压事件
    public func drain(): ArrayList<String> {
        synchronized(mtx) {
            let out = ArrayList<String>()
            for (e in buffer) {
                out.add(e)
            }
            buffer.clear()
            out
        }
    }

    public func pending(): Int64 {
        synchronized(mtx) {
            buffer.size
        }
    }
}

public class EventBusWeb {
    private let mtx = ReentrantMutex()
    private let subscribers = ArrayList<EventSubscriber>()
    private var published: Int64 = 0
    private var nextId: Int64 = 1

    public func subscribe(): EventSubscriber {
        synchronized(mtx) {
            let s = EventSubscriber(nextId)
            nextId += 1
            subscribers.add(s)
            return s
        }
    }

    public func unsubscribe(s: EventSubscriber): Unit {
        synchronized(mtx) {
            var i = 0
            while (i < subscribers.size) {
                if (subscribers[i].id == s.id) {
                    subscribers.remove(at: i)
                } else {
                    i += 1
                }
            }
        }
    }

    public func publish(event: String): Unit {
        synchronized(mtx) {
            published += 1
            for (s in subscribers) {
                s.offer(event)
            }
        }
    }

    public func count(): Int64 {
        synchronized(mtx) {
            published
        }
    }

    public func subscriberCount(): Int64 {
        synchronized(mtx) {
            subscribers.size
        }
    }
}

// ============================ 服务器 ============================

public class HttpServer {
    private let host: String
    private let port: UInt16
    private let routes = RouteTable()
    public let events = EventBusWeb()
    private let limiter = TokenBucketRateLimiter(capacity: 30.0, refillRate: 10.0)
    private let apiToken: Option<String>
    private let requireTokenWhenPublic: Bool
    private var running = false
    private let mtx = ReentrantMutex()
    private var servedCount: Int64 = 0

    public init(host!: String = "127.0.0.1", port!: UInt16 = 5000u16,
        apiToken!: Option<String> = None, requireTokenWhenPublic!: Bool = true) {
        this.host = host
        this.port = port
        this.apiToken = apiToken
        this.requireTokenWhenPublic = requireTokenWhenPublic
    }

    public func get(path: String, h: Handler): Unit {
        routes.add("GET", path, h)
    }

    public func post(path: String, h: Handler): Unit {
        routes.add("POST", path, h)
    }

    public func delete(path: String, h: Handler): Unit {
        routes.add("DELETE", path, h)
    }

    public func isRunning(): Bool {
        synchronized(mtx) {
            running
        }
    }

    public func servedRequests(): Int64 {
        synchronized(mtx) {
            servedCount
        }
    }

    // 鉴权判定：非回环监听 + requireTokenWhenPublic → 必须带正确 token
    func isAuthorized(req: HttpRequest): Bool {
        let loopback = this.host == "127.0.0.1" || this.host == "localhost" || this.host == "::1"
        if (loopback || !this.requireTokenWhenPublic) {
            // 回环且未配 token → 放行；配置了 token 仍强制校验
            match (this.apiToken) {
                case Some(t) =>
                    match (req.bearerToken()) {
                        case Some(bt) => bt == t
                        case None => false
                    }
                case None => true
            }
        } else {
            // 公网监听：必须配 token 且匹配
            var ok = false
            match (this.apiToken) {
                case Some(t) =>
                    match (req.bearerToken()) {
                        case Some(bt) => ok = bt == t
                        case None => ok = false
                    }
                case None => ok = false
            }
            ok
        }
    }

    /*
     * 单连接处理：解析请求 → 限流 → 鉴权 → 路由 → 响应。
     * SSE 路径（isSse=true 的处理器）由处理器自行写 socket——简化：SSE 以
     * chunked 短推送模拟（推送已积累事件后关闭），保持纯函数式 Handler。
     */
    func handleClient(sock: TcpSocket): Unit {
        try {
            let reqOpt = parseRequest(sock)
            let req = match (reqOpt) {
                case Some(r0) => r0
                case None =>
                    sock.close()
                    return
            }
            synchronized(mtx) {
                servedCount += 1
            }
            // 限流
            if (!limiter.tryAcquire().allowed) {
                writeResponse(sock, HttpResponse.tooManyRequests())
                sock.close()
                return
            }
            // 鉴权（/health 探活免鉴权）
            if (req.path != "/health" && !isAuthorized(req)) {
                writeResponse(sock, HttpResponse.unauthorized())
                sock.close()
                return
            }
            // 路由
            let resp = match (routes.lookup(req.method, req.path)) {
                case Some(h) =>
                    try {
                        h(req)
                    } catch (_: Exception) {
                        HttpResponse.json(500, "{\"error\":\"internal\"}")
                    }
                case None =>
                    if (routes.pathExists(req.path)) {
                        HttpResponse.json(405, "{\"error\":\"method not allowed\"}")
                    } else {
                        HttpResponse.notFound()
                    }
            }
            writeResponse(sock, resp)
            sock.close()
        } catch (_: Exception) {
            try {
                sock.close()
            } catch (_: Exception) {
                ()
            }
        }
    }

    // 启动（阻塞 accept 循环；测试侧用 spawn 包裹）
    public func serve(): Unit {
        let addr = IPSocketAddress.parse("${host}:${port}")
        let server = TcpServerSocket(bindAt: addr)
        server.bind()
        synchronized(mtx) {
            running = true
        }
        while (true) {
            let status = synchronized(mtx) {
                running
            }
            if (!status) {
                break
            }
            let sock = server.accept()
            let s = sock
            spawn {
                this.handleClient(s)
            }
        }
        server.close()
    }

    public func stop(): Unit {
        synchronized(mtx) {
            running = false
        }
    }
}

// ============================ 解析与写出 ============================

func parseRequest(sock: TcpSocket): Option<HttpRequest> {
    var buf = Array<UInt8>(65536, repeat: 0u8)
    var total = 0
    // 读到头部结束（\r\n\r\n）或超量
    var headerEnd = -1
    while (total < buf.size) {
        let chunk = Array<UInt8>(4096, repeat: 0u8)
        let n = sock.read(chunk)
        if (n <= 0) {
            break
        }
        for (i in 0..n) {
            buf[total + i] = chunk[i]
        }
        total += n
        headerEnd = findDoubleCrlfWeb(buf, total)
        if (headerEnd >= 0) {
            break
        }
    }
    if (total == 0 || headerEnd < 0) {
        return None
    }
    let headText = String.fromUtf8(buf[0..headerEnd])
    let lines = headText.split("\r\n")
    if (lines.size == 0) {
        return None
    }
    let reqLine = lines[0].split(" ")
    if (reqLine.size < 2) {
        return None
    }
    let method = reqLine[0]
    let path = reqLine[1]
    let headers = HashMap<String, String>()
    for (i in 1..lines.size) {
        let kv = lines[i].split(":")
        if (kv.size >= 2) {
            headers.add(kv[0].toLowerCaseAsciiWeb(), kv[1].trimAsciiWeb())
        }
    }
    // body（Content-Length；简单场景一次读到位）
    var bodyLen = 0
    match (headers.get("content-length")) {
        case Some(v) =>
            try {
                bodyLen = Int64.parse(v.trimAsciiWeb())
            } catch (_: Exception) {
                bodyLen = 0
            }
        case None => ()
    }
    var body = Array<UInt8>(0, { _ => 0u8 })
    if (bodyLen > 0) {
        let bodyStart = headerEnd + 4
        let already = total - bodyStart
        var got = 0
        if (already > 0) {
            let take = if (already > bodyLen) { bodyLen } else { already }
            body = Array<UInt8>(bodyLen, { _ => 0u8 })
            for (i in 0..take) {
                body[i] = buf[bodyStart + i]
            }
            got = take
        } else {
            body = Array<UInt8>(bodyLen, { _ => 0u8 })
        }
        // 剩余部分继续读
        while (got < bodyLen) {
            let chunk = Array<UInt8>(4096, repeat: 0u8)
            let n = sock.read(chunk)
            if (n <= 0) {
                break
            }
            for (i in 0..n) {
                if (got + i < bodyLen) {
                    body[got + i] = chunk[i]
                }
            }
            got += n
        }
    }
    Some(HttpRequest(method, path, headers, body))
}

func findDoubleCrlfWeb(d: Array<UInt8>, n: Int64): Int64 {
    var i = 0
    while (i + 3 < n) {
        if (d[i] == 0x0Du8 && d[i + 1] == 0x0Au8 && d[i + 2] == 0x0Du8 && d[i + 3] == 0x0Au8) {
            return i
        }
        i += 1
    }
    -1
}

func writeResponse(sock: TcpSocket, resp: HttpResponse): Unit {
    var sb = StringBuilder()
    sb.append("HTTP/1.1 ${resp.status} ${statusText(resp.status)}\r\n")
    sb.append("Content-Type: ${resp.contentType}\r\n")
    sb.append("Content-Length: ${resp.body.size}\r\n")
    sb.append("Connection: close\r\n")
    for ((k, v) in resp.extraHeaders) {
        sb.append("${k}: ${v}\r\n")
    }
    sb.append("\r\n")
    sock.write(sb.toString().toArray())
    if (resp.body.size > 0) {
        sock.write(resp.body)
    }
}

extend String {
    func trimAsciiWeb(): String {
        let rs = this.toRuneArray()
        var s = 0
        var e = rs.size
        while (s < e && (rs[s] == r' ' || rs[s] == r'\t' || rs[s] == r'\r' || rs[s] == r'\n')) {
            s += 1
        }
        while (e > s && (rs[e - 1] == r' ' || rs[e - 1] == r'\t' || rs[e - 1] == r'\r' || rs[e - 1] == r'\n')) {
            e -= 1
        }
        let sb = StringBuilder()
        for (i in s..e) {
            sb.append(rs[i])
        }
        sb.toString()
    }
}
