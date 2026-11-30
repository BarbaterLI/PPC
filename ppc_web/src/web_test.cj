package ppc_web

/*
 * T4.4 测试：HTTP 服务器端到端（本机回环）。
 *  - 路由（GET/POST/DELETE、404/405）
 *  - Bearer 鉴权（公网监听必填、回环放行）
 *  - 限流（429）
 *  - SSE 事件总线（发布/订阅/积压）
 */

import std.collection.ArrayList
import std.net.IPSocketAddress
import std.net.TcpSocket
import std.unittest.*
import std.convert.Parsable
import std.time.*
import std.unittest.testmacro

func webAssert(cond: Bool, msg: String): Unit {
    if (!cond) {
        throw IllegalArgumentException("断言失败: ${msg}")
    }
}

// 起服务器（固定端口；测试串行使用不同端口避免冲突）
func startServer(port: UInt16, token: Option<String>): HttpServer {
    let server = HttpServer(host: "127.0.0.1", port: port, apiToken: token)
    server.get("/health", { _ => HttpResponse.json(200, "{\"status\":\"ok\"}") })
    server.get("/api/tasks", { _ => HttpResponse.json(200, "{\"tasks\":[]}") })
    server.post("/api/tasks", { req =>
        server.events.publish("task-created:${req.bodyText()}")
        HttpResponse.json(201, "{\"created\":true}")
    })
    server.delete("/api/tasks/1", { _ => HttpResponse.json(200, "{\"deleted\":1}") })
    spawn {
        server.serve()
    }
    // 等待就绪（探测 /health）
    var ready = false
    var tries = 0
    while (!ready && tries < 50) {
        match (httpGet(port, "/health")) {
            case Some((code, _)) => ready = code == 200
            case None => ()
        }
        tries += 1
    }
    server
}

// 简易 HTTP 客户端（一次请求-响应）
func httpCall(port: UInt16, method: String, path: String, body!: String = "",
    token!: Option<String> = None): Option<(Int64, String)> {
    try {
        let sock = TcpSocket("127.0.0.1", port)
        sock.connect(timeout: Duration.millisecond * 5000)
        var req = StringBuilder()
        req.append("${method} ${path} HTTP/1.1\r\n")
        req.append("Host: 127.0.0.1\r\n")
        let bodyBytes = body.toArray()
        req.append("Content-Length: ${bodyBytes.size}\r\n")
        match (token) {
            case Some(t) => req.append("Authorization: Bearer ${t}\r\n")
            case None => ()
        }
        req.append("Connection: close\r\n\r\n")
        sock.write(req.toString().toArray())
        if (bodyBytes.size > 0) {
            sock.write(bodyBytes)
        }
        // 读响应
        var buf = Array<UInt8>(65536, repeat: 0u8)
        var total = 0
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
        }
        sock.close()
        if (total == 0) {
            return None
        }
        let text = String.fromUtf8(buf[0..total])
        // 状态行 + 头 + 体
        let parts = text.split("\r\n\r\n")
        if (parts.size < 2) {
            return None
        }
        let head = parts[0]
        let statusLine = head.split("\r\n")[0].split(" ")
        var code = 0
        try {
            code = Int64.parse(statusLine[1])
        } catch (_: Exception) {
            code = 0
        }
        // 找到头结束的精确位置取 body（parts[1] 丢掉了 \r\n 内容）
        let sepIdx = text.indexOf("\r\n\r\n")
        let bodyText = match (sepIdx) {
            case Some(i) => text[(i + 4)..text.size]
            case None => parts[1]
        }
        return Some((code, bodyText))
    } catch (_: Exception) {
        return None
    }
}

func httpGet(port: UInt16, path: String): Option<(Int64, String)> {
    httpCall(port, "GET", path)
}

@Test
func testWebRoutingBasics(): Unit {
    let server = startServer(18501u16, None)
    // GET
    match (httpGet(18501u16, "/health")) {
        case Some((code, body)) =>
            webAssert(code == 200, "health 200: ${code}")
            webAssert(body.contains("ok"), "health 体")
        case None => webAssert(false, "health 应答")
    }
    match (httpGet(18501u16, "/api/tasks")) {
        case Some((code, _)) => webAssert(code == 200, "GET tasks 200")
        case None => webAssert(false, "tasks 应答")
    }
    // POST（带 body）
    match (httpCall(18501u16, "POST", "/api/tasks", body: "{\"name\":\"t1\"}")) {
        case Some((code, body)) =>
            webAssert(code == 201, "POST 201: ${code}")
            webAssert(body.contains("created"), "POST 体")
        case None => webAssert(false, "POST 应答")
    }
    // DELETE
    match (httpCall(18501u16, "DELETE", "/api/tasks/1")) {
        case Some((code, _)) => webAssert(code == 200, "DELETE 200")
        case None => webAssert(false, "DELETE 应答")
    }
    // 404
    match (httpGet(18501u16, "/nope")) {
        case Some((code, _)) => webAssert(code == 404, "404: ${code}")
        case None => webAssert(false, "404 应答")
    }
    // 405（路径存在方法不对）
    match (httpCall(18501u16, "POST", "/health")) {
        case Some((code, _)) => webAssert(code == 405, "405: ${code}")
        case None => webAssert(false, "405 应答")
    }
    server.stop()
}

@Test
func testWebAuthAndRateLimit(): Unit {
    // 带 token：无 token 401，错 token 401，对 token 200
    let server = startServer(18502u16, Some("secret-1"))
    match (httpGet(18502u16, "/api/tasks")) {
        case Some((code, _)) => webAssert(code == 401, "无 token 401: ${code}")
        case None => webAssert(false, "应答")
    }
    match (httpCall(18502u16, "GET", "/api/tasks", token: Some("wrong"))) {
        case Some((code, _)) => webAssert(code == 401, "错 token 401: ${code}")
        case None => webAssert(false, "应答")
    }
    match (httpCall(18502u16, "GET", "/api/tasks", token: Some("secret-1"))) {
        case Some((code, _)) => webAssert(code == 200, "对 token 200: ${code}")
        case None => webAssert(false, "应答")
    }
    // health 免鉴权
    match (httpGet(18502u16, "/health")) {
        case Some((code, _)) => webAssert(code == 200, "health 免鉴权")
        case None => webAssert(false, "应答")
    }
    server.stop()
    // 限流：独立服务器打满 30 桶
    let server2 = startServer(18503u16, None)
    var got429 = false
    for (i in 0..45) {
        match (httpGet(18503u16, "/health")) {
            case Some((code, _)) =>
                if (code == 429) {
                    got429 = true
                }
            case None => ()
        }
        if (got429) {
            break
        }
    }
    webAssert(got429, "限流触发 429")
    server2.stop()
}

@Test
func testWebEventBus(): Unit {
    let bus = EventBusWeb()
    webAssert(bus.subscriberCount() == 0, "初始无订阅")
    let s1 = bus.subscribe()
    let s2 = bus.subscribe()
    webAssert(bus.subscriberCount() == 2, "两个订阅")
    bus.publish("{\"event\":\"started\"}")
    bus.publish("{\"event\":\"progress\",\"pct\":50}")
    webAssert(bus.count() == 2, "发布计数")
    let d1 = s1.drain()
    let d2 = s2.drain()
    webAssert(d1.size == 2 && d2.size == 2, "两个订阅者各收 2 条")
    webAssert(d1[0].contains("started"), "事件内容")
    webAssert(s1.drain().size == 0, "drain 后清空")
    bus.unsubscribe(s1)
    webAssert(bus.subscriberCount() == 1, "退订后 1")
    bus.publish("x")
    webAssert(s1.pending() == 0, "退订后不再收")
    webAssert(s2.pending() == 1, "存活的订阅者收到")
}
