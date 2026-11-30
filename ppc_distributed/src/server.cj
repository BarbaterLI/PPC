package ppc_distributed

/*
 * 节点 HTTP 服务端 + 主控 HTTP 服务端（对齐 Python src/distributed/
 * node_server.py 与 master_http_server.py 的端点语义）。
 *
 * 节点端点：POST /api/v1/convert（合成）、GET /api/v1/health（健康+统计）
 * 主控端点：POST /api/v1/convert（分发）、GET /api/v1/stats、
 *           POST /api/v1/workers（注册）、DELETE /api/v1/workers/{id}
 * 转换回调注入（默认回显假实现，真实管线由 ppc 主程序装配）。
 */

import std.collection.ArrayList
import std.collection.concurrent.LinkedBlockingQueue
import std.io.StringReader
import std.sync.{ReentrantMutex, AtomicInt64, SyncCounter}
import stdx.encoding.json.{JsonValue, JsonKind, JsonObject, JsonString, JsonInt, JsonFloat, JsonBool, JsonNull, JsonArray}
import stdx.log.NoopLogger
import stdx.net.http.*

// ============================ JSON 小助手 ============================

func jsonKindIsObj(v: JsonValue): Bool {
    match (v.kind()) {
        case JsonKind.JsObject => true
        case _ => false
    }
}

func jStr(obj: JsonObject, key: String): String {
    match (obj.get(key)) {
        case Some(v) =>
            match (v.kind()) {
                case JsonKind.JsString => v.asString().getValue()
                case _ => ""
            }
        case None => ""
    }
}

func jNum(obj: JsonObject, key: String): Int64 {
    match (obj.get(key)) {
        case Some(v) =>
            match (v.kind()) {
                case JsonKind.JsInt => v.asInt().getValue()
                case _ => 0
            }
        case None => 0
    }
}

// ============================ 节点服务端 ============================

/*
 * 节点 HTTP 服务器：本地转换执行器（convert 回调注入）+ 健康统计。
 * convert 回调：TaskAssignment → (成功, 错误)；默认实现恒失败
 * 「no converter installed」（fallback：真实管线由主程序装配）。
 */
public class NodeServer {
    private let server: Server
    private let portWanted: Int64
    private let mtx = ReentrantMutex()
    private let totalRequests = AtomicInt64(0)
    private let successfulRequests = AtomicInt64(0)
    private let failedRequests = AtomicInt64(0)
    private let currentConcurrency = AtomicInt64(0)
    private let maxConcurrencyWanted = AtomicInt64(4)
    public let nodeId: String
    private let converter: (TaskAssignment) -> (Bool, Option<String>)

    public init(port!: Int64 = 0,
        nodeId!: String = "worker-1",
        maxConcurrency!: Int64 = 4,
        bindAddr!: String = "127.0.0.1",
        converter!: (TaskAssignment) -> (Bool, Option<String>) = {
            _: TaskAssignment => (false, Some("no converter installed"))
        }) {
        this.portWanted = port
        this.nodeId = nodeId
        this.converter = converter
        this.maxConcurrencyWanted.store(maxConcurrency)
        this.server = ServerBuilder()
            .addr(bindAddr)
            .port(UInt16(port))
            .logger(NoopLogger())
            .build()
        let node = this
        this.server.distributor.register("/api/v1/health", {
            context: HttpContext =>
                context.responseBuilder
                    .header("Content-Type", "application/json")
                    .body(node.healthJson())
        })
        this.server.distributor.register("/api/v1/stats", {
            context: HttpContext =>
                context.responseBuilder
                    .header("Content-Type", "application/json")
                    .body(node.statsJson())
        })
        this.server.distributor.register("/api/v1/convert", {
            context: HttpContext =>
                node.handleConvert(context)
        })
        // synthesize：单段合成（对齐 Python node_server 的同义端点）
        this.server.distributor.register("/api/v1/synthesize", {
            context: HttpContext =>
                node.handleConvert(context)
        })
        this.server.distributor.register("/api/v1/configure", {
            context: HttpContext =>
                node.handleConfigure(context)
        })
    }

    /*
     * GET /api/v1/stats：对齐 Python TTSNodeService.to_dict 的统计面。
     */
    public func statsJson(): String {
        let o = JsonObject()
        o.put("status", JsonString("healthy"))
        o.put("role", JsonString("worker"))
        o.put("node_id", JsonString(this.nodeId))
        o.put("max_concurrency", JsonInt(this.maxConcurrencyWanted.load()))
        let stats = JsonObject()
        stats.put("current_concurrency", JsonInt(this.currentConcurrency.load()))
        stats.put("total_requests", JsonInt(this.totalRequests.load()))
        stats.put("successful_requests", JsonInt(this.successfulRequests.load()))
        stats.put("failed_requests", JsonInt(this.failedRequests.load()))
        o.put("stats", stats)
        o.toJsonString()
    }

    /*
     * POST /api/v1/configure：运行时重配（对齐 handle_configure：
     * max_concurrency=0 自锁、非法值 400、成功返回 202）。
     */
    public func handleConfigure(context: HttpContext): Unit {
        let requestText = StringReader(context.request.body).readToEnd()
        var ok = false
        var msg = "bad request"
        var status = 200u16
        try {
            let v = JsonValue.fromStr(requestText)
            if (jsonKindIsObj(v)) {
                let obj = v.asObject()
                match (obj.get("max_concurrency")) {
                    case Some(mc) =>
                        match (mc.kind()) {
                            case JsonKind.JsInt =>
                                let n = mc.asInt().getValue()
                                if (n <= 0) {
                                    msg = "max_concurrency must be positive"
                                    status = 400u16
                                } else {
                                    this.maxConcurrencyWanted.store(n)
                                    ok = true
                                    msg = "configured"
                                    status = 202u16
                                }
                            case _ =>
                                msg = "max_concurrency must be an integer"
                                status = 400u16
                        }
                    case None =>
                        msg = "missing max_concurrency"
                        status = 400u16
                }
            }
        } catch (_: Exception) {
            msg = "invalid json"
            status = 400u16
        }
        let o = JsonObject()
        o.put("success", JsonBool(ok))
        o.put("message", JsonString(msg))
        context.responseBuilder
            .status(status)
            .header("Content-Type", "application/json")
            .body(o.toJsonString())
    }

    private func healthJson(): String {
        let o = JsonObject()
        let stats = JsonObject()
        stats.put("current_concurrency", JsonInt(this.currentConcurrency.load()))
        stats.put("total_requests", JsonInt(this.totalRequests.load()))
        stats.put("successful_requests", JsonInt(this.successfulRequests.load()))
        stats.put("failed_requests", JsonInt(this.failedRequests.load()))
        o.put("status", JsonString("healthy"))
        o.put("stats", stats)
        o.toJsonString()
    }

    private func handleConvert(context: HttpContext): Unit {
        this.totalRequests.fetchAdd(1)
        let requestText = StringReader(context.request.body).readToEnd()
        var ok = false
        var err: Option<String> = Some("bad request")
        var taskOut = ""
        var voice = ""
        try {
            let v = JsonValue.fromStr(requestText)
            if (jsonKindIsObj(v)) {
                let obj = v.asObject()
                taskOut = jStr(obj, "text")
                voice = jStr(obj, "voice")
                var rate = jStr(obj, "rate")
                if (rate.size == 0) {
                    rate = "+0%"
                }
                var outPath = jStr(obj, "output_path")
                if (outPath.size == 0) {
                    outPath = "output.mp3"
                }
                let task = TaskAssignment("req-${this.totalRequests.load()}", taskOut, voice, rate, outPath)
                this.currentConcurrency.fetchAdd(1)
                let (succ, e) = this.converter(task)
                this.currentConcurrency.fetchSub(1)
                ok = succ
                err = e
            }
        } catch (e: Exception) {
            err = Some("${e}")
        }
        let o = JsonObject()
        if (ok) {
            this.successfulRequests.fetchAdd(1)
            o.put("success", JsonBool(true))
            o.put("task_id", JsonString("req-${this.totalRequests.load()}"))
        } else {
            this.failedRequests.fetchAdd(1)
            o.put("success", JsonBool(false))
            match (err) {
                case Some(e) => o.put("error", JsonString(e))
                case None => o.put("error", JsonNull())
            }
        }
        context.responseBuilder
            .header("Content-Type", "application/json")
            .body(o.toJsonString())
    }

    // 后台启动；返回实际监听端口
    public func start(): Int64 {
        let ready = SyncCounter(1)
        this.server.afterBind({ => ready.dec() })
        spawn {
            this.server.serve()
        }
        ready.waitUntilZero()
        Int64(this.server.port)
    }

    public func stop(): Unit {
        this.server.closeGracefully()
    }
}

// ============================ HTTP 节点检查器 ============================

/*
 * 真实 HTTP 健康检查：GET {base}/api/v1/health → 200 且 JSON 解析成功
 * 即健康，并回填节点统计（对齐 HealthChecker.check_node）。
 */
public class HttpNodeHealthChecker {
    private let client: Client

    public init() {
        this.client = ClientBuilder().noProxy().logger(NoopLogger()).build()
    }

    public func close(): Unit {
        this.client.close()
    }

    public func checkNode(node: NodeInfo): Bool {
        try {
            let request = HttpRequestBuilder()
                .get()
                .url("${node.baseUrl}/api/v1/health")
                .header("Connection", "close")
                .build()
            let response = this.client.send(request)
            if (response.status != 200u16) {
                return false
            }
            let text = StringReader(response.body).readToEnd()
            let v = JsonValue.fromStr(text)
            if (!jsonKindIsObj(v)) {
                return false
            }
            let obj = v.asObject()
            match (obj.get("stats")) {
                case Some(statsV) =>
                    if (jsonKindIsObj(statsV)) {
                        let stats = statsV.asObject()
                        node.currentConcurrency = jNum(stats, "current_concurrency")
                        node.totalRequests = jNum(stats, "total_requests")
                        node.successfulRequests = jNum(stats, "successful_requests")
                        node.failedRequests = jNum(stats, "failed_requests")
                    }
                case None => ()
            }
            true
        } catch (_: Exception) {
            false
        }
    }
}
