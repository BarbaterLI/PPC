package ppc_distributed

/*
 * 分布式主控（对齐 Python src/distributed/processing_unit.py 的
 * MasterUnit + master_http_server.py 的 MasterHttpServer）。
 *
 *  - HttpNodeExecutor：把调度器的 execute 回调落到节点 HTTP 端点
 *    （POST {base}/api/v1/convert），测量耗时并解析成功/错误。
 *  - MasterServer：主控 HTTP 服务端，5 个端点——
 *      POST   /api/v1/convert  分发任务（单任务或 tasks 批量）
 *      GET    /api/v1/health   健康
 *      GET    /api/v1/stats    节点与任务聚合统计
 *      POST   /api/v1/workers  注册 worker（{"address":"host:port"}）
 *      DELETE /api/v1/workers  摘除 worker
 *  - 无可用 worker 时：payload 带 local_fallback 或主控开启
 *    localFallback 且装配了本地转换器 → 本机兜底执行
 *    （对齐 MasterUnit.handle_convert_request 的转发/兜底语义）。
 */

import std.collection.ArrayList
import std.io.StringReader
import std.sync.{ReentrantMutex, AtomicInt64, SyncCounter}
import std.time.DateTime
import stdx.encoding.json.{JsonValue, JsonKind, JsonObject, JsonString, JsonInt, JsonFloat, JsonBool, JsonNull, JsonArray}
import stdx.log.NoopLogger
import stdx.net.http.*

// ============================ HTTP 节点执行器 ============================

/*
 * 调度执行回调的 HTTP 落地：POST 节点 /api/v1/convert。
 * 返回 (成功, 耗时秒, 错误)；网络/协议异常按失败处理（调度器重试）。
 */
public class HttpNodeExecutor {
    private let client: Client

    public init() {
        this.client = ClientBuilder().noProxy().logger(NoopLogger()).build()
    }

    public func close(): Unit {
        this.client.close()
    }

    public func execute(task: TaskAssignment, node: NodeInfo): (Bool, Float64, Option<String>) {
        let t0 = nowMsF()
        let dur = (nowMsF() - t0) / 1000.0
        try {
            let payload = JsonObject()
            payload.put("text", JsonString(task.text))
            payload.put("voice", JsonString(task.voice))
            payload.put("rate", JsonString(task.rate))
            payload.put("output_path", JsonString(task.outputPath))
            let request = HttpRequestBuilder()
                .post()
                .url("${node.baseUrl}/api/v1/convert")
                .header("Content-Type", "application/json")
                .header("Connection", "close")
                .body(payload.toJsonString())
                .build()
            let response = this.client.send(request)
            if (response.status != 200u16) {
                return (false, dur, Some("HTTP ${response.status}"))
            }
            let text = StringReader(response.body).readToEnd()
            let v = JsonValue.fromStr(text)
            if (!jsonKindIsObj(v)) {
                return (false, dur, Some("bad node response"))
            }
            let obj = v.asObject()
            var ok = false
            match (obj.get("success")) {
                case Some(s) =>
                    match (s.kind()) {
                        case JsonKind.JsBool => ok = s.asBool().getValue()
                        case _ => ok = false
                    }
                case None => ok = false
            }
            if (ok) {
                return (true, dur, None)
            }
            var err = "node reported failure"
            match (obj.get("error")) {
                case Some(e) =>
                    match (e.kind()) {
                        case JsonKind.JsString => err = e.asString().getValue()
                        case _ => ()
                    }
                case None => ()
            }
            (false, dur, Some(err))
        } catch (e: Exception) {
            (false, dur, Some("forward failed: ${e}"))
        }
    }
}

func nowMsF(): Float64 {
    Float64(DateTime.nowUTC().toUnixTimeStamp().toMilliseconds())
}

/*
 * 地址规范化（对齐 Python 的 worker 地址处理）：
 * "host:port" / "http://host:port" / "https://host:port" → baseUrl；
 * 缺端口默认 8000（节点默认端口）。
 */
public func normalizeWorkerBaseUrl(address: String): String {
    var a = address.trimAscii()
    if (a.startsWith("http://")) {
        a = a["http://".size..a.size]
    } else if (a.startsWith("https://")) {
        a = a["https://".size..a.size]
    }
    a = a.trimAscii()
    if (a.endsWith("/")) {
        a = a[0..a.size - 1]
    }
    if (!a.contains(":")) {
        a = "${a}:8000"
    }
    "http://${a}"
}

// 从地址生成稳定节点 ID（host-port 形式，非法字符替换为 -）
public func nodeIdFromAddress(address: String): String {
    var a = normalizeWorkerBaseUrl(address)["http://".size..normalizeWorkerBaseUrl(address).size]
    var sb = StringBuilder()
    for (r in a.toRuneArray()) {
        let c = UInt32(r)
        let ok = (c >= 0x30u32 && c <= 0x39u32) || (c >= 0x61u32 && c <= 0x7Au32) ||
            (c >= 0x41u32 && c <= 0x5Au32) || c == 0x2Du32 || c == 0x2Eu32
        if (ok) {
            sb.append(r)
        } else {
            sb.append('-')
        }
    }
    sb.toString()
}

// ============================ 主控服务端 ============================

public class MasterServer {
    private let server: Server
    private let pool = NodePool()
    private let scheduler = DistributedScheduler(pool)
    private let executor = HttpNodeExecutor()
    private let localFallbackEnabled: Bool
    private let localConverter: Option<(TaskAssignment) -> (Bool, Option<String>)>
    private let convertSeq = AtomicInt64(0)

    public init(port!: Int64 = 0,
        bindAddr!: String = "127.0.0.1",
        localFallback!: Bool = false,
        localConverter!: Option<(TaskAssignment) -> (Bool, Option<String>)> = None) {
        this.localFallbackEnabled = localFallback
        this.localConverter = localConverter
        this.server = ServerBuilder()
            .addr(bindAddr)
            .port(UInt16(port))
            .logger(NoopLogger())
            .build()
        let m = this
        this.server.distributor.register("/api/v1/convert", {
            context: HttpContext => m.handleConvert(context)
        })
        this.server.distributor.register("/api/v1/health", {
            context: HttpContext =>
                context.responseBuilder
                    .header("Content-Type", "application/json")
                    .body(m.healthJson())
        })
        this.server.distributor.register("/api/v1/stats", {
            context: HttpContext =>
                context.responseBuilder
                    .header("Content-Type", "application/json")
                    .body(m.statsJson())
        })
        this.server.distributor.register("/api/v1/workers", {
            context: HttpContext =>
                // stdx 分发器不区分方法：同路径单处理器内按 method 分发
                if (context.request.method == "DELETE") {
                    m.handleWorkersDelete(context)
                } else {
                    m.handleWorkersPost(context)
                }
        })
    }

    // ---------------- 转发/兜底 ----------------

    /*
     * POST /api/v1/convert：
     *  - {"text","voice","rate","output_path","local_fallback"?} 单任务
     *  - {"tasks":[{...},...],"local_fallback"?} 批量
     * 返回 ConvertResult 形状：{success,total,completed,failed,error}。
     */
    public func handleConvert(context: HttpContext): Unit {
        let requestText = StringReader(context.request.body).readToEnd()
        var total: Int64 = 0
        var completed: Int64 = 0
        var failed: Int64 = 0
        var lastError: Option<String> = Some("bad request")
        var wantLocal = this.localFallbackEnabled
        try {
            let v = JsonValue.fromStr(requestText)
            if (jsonKindIsObj(v)) {
                let obj = v.asObject()
                match (obj.get("local_fallback")) {
                    case Some(lf) =>
                        match (lf.kind()) {
                            case JsonKind.JsBool => wantLocal = wantLocal || lf.asBool().getValue()
                            case _ => ()
                        }
                    case None => ()
                }
                let tasks = ArrayList<TaskAssignment>()
                match (obj.get("tasks")) {
                    case Some(arr) =>
                        match (arr.kind()) {
                            case JsonKind.JsArray =>
                                let ja = arr.asArray()
                                for (i in 0..ja.size()) {
                                    match (ja.get(i)) {
                                        case Some(item) =>
                                            if (jsonKindIsObj(item)) {
                                                tasks.add(taskFromObj(item.asObject(), "m-${this.convertSeq.fetchAdd(1)}"))
                                            }
                                        case None => ()
                                    }
                                }
                            case _ => ()
                        }
                    case None =>
                        tasks.add(taskFromObj(obj, "m-${this.convertSeq.fetchAdd(1)}"))
                }
                total = Int64(tasks.size)
                for (t in tasks) {
                    let _ = this.scheduler.submit(t)
                }
                // 健康检查刷新节点状态后调度一轮
                let checker = HttpNodeHealthChecker()
                try {
                    this.pool.checkAll({
                        n: NodeInfo => checker.checkNode(n)
                    })
                } finally {
                    checker.close()
                }
                let _ = this.scheduler.scheduleRound({
                    t: TaskAssignment, n: NodeInfo => this.executor.execute(t, n)
                })
                // 无可用节点的任务：本机兜底（fallback 原则）
                if (wantLocal) {
                    for (t in tasks) {
                        match (t.status) {
                            case DistTaskStatus.Pending | DistTaskStatus.Retrying =>
                                match (this.localConverter) {
                                    case Some(conv) =>
                                        t.attempts += 1
                                        let (ok, err) = conv(t)
                                        if (ok) {
                                            t.status = DistTaskStatus.Completed
                                            t.error = None
                                        } else {
                                            t.status = DistTaskStatus.Failed
                                            t.error = err
                                        }
                                    case None => ()
                                }
                            case _ => ()
                        }
                    }
                }
                for (t in tasks) {
                    match (t.status) {
                        case DistTaskStatus.Completed => completed += 1
                        case DistTaskStatus.Failed =>
                            failed += 1
                            lastError = t.error
                        case _ => ()
                    }
                }
                if (completed == total && total > 0) {
                    lastError = None
                } else if (completed + failed < total) {
                    if (!wantLocal || this.localConverter.isNone()) {
                        lastError = Some("No workers available and local fallback disabled")
                    }
                }
            }
        } catch (e: Exception) {
            lastError = Some("${e}")
        }
        let o = JsonObject()
        o.put("success", JsonBool(total > 0 && completed == total))
        o.put("total", JsonInt(total))
        o.put("completed", JsonInt(completed))
        o.put("failed", JsonInt(failed))
        match (lastError) {
            case Some(e) => o.put("error", JsonString(e))
            case None => o.put("error", JsonNull())
        }
        context.responseBuilder
            .header("Content-Type", "application/json")
            .body(o.toJsonString())
    }

    private func taskFromObj(obj: JsonObject, id: String): TaskAssignment {
        var text = jStr(obj, "text")
        var voice = jStr(obj, "voice")
        var rate = jStr(obj, "rate")
        var out = jStr(obj, "output_path")
        if (rate.size == 0) {
            rate = "+0%"
        }
        if (out.size == 0) {
            out = "output.mp3"
        }
        TaskAssignment(id, text, voice, rate, out)
    }

    private func healthJson(): String {
        let o = JsonObject()
        o.put("status", JsonString("healthy"))
        o.put("role", JsonString("master"))
        o.put("workers", JsonInt(Int64(this.pool.allNodes().size)))
        o.toJsonString()
    }

    /*
     * GET /api/v1/stats：节点明细 + 任务聚合（对齐 master 统计面）。
     */
    public func statsJson(): String {
        let o = JsonObject()
        o.put("role", JsonString("master"))
        let nodes = JsonArray()
        for (n in this.pool.allNodes()) {
            let no = JsonObject()
            no.put("node_id", JsonString(n.nodeId))
            no.put("base_url", JsonString(n.baseUrl))
            no.put("status", JsonString(n.status.value()))
            no.put("current_concurrency", JsonInt(n.currentConcurrency))
            no.put("max_concurrency", JsonInt(n.maxConcurrency))
            no.put("total_requests", JsonInt(n.totalRequests))
            no.put("successful_requests", JsonInt(n.successfulRequests))
            no.put("failed_requests", JsonInt(n.failedRequests))
            no.put("success_rate", JsonFloat(n.successRate()))
            nodes.add(no)
        }
        o.put("nodes", nodes)
        let (completed, failed, pending) = this.scheduler.stats()
        let tasks = JsonObject()
        tasks.put("completed", JsonInt(completed))
        tasks.put("failed", JsonInt(failed))
        tasks.put("pending", JsonInt(pending))
        tasks.put("scheduled", JsonInt(this.scheduler.scheduledCount.load()))
        o.put("tasks", tasks)
        o.toJsonString()
    }

    // ---------------- worker 注册/摘除 ----------------

    /*
     * POST /api/v1/workers：{"address":"host:port"} → 注册。
     * 重复地址幂等（覆盖并发设置）。
     * 响应 201（对齐 Python 动态注册返回码）。
     */
    public func handleWorkersPost(context: HttpContext): Unit {
        let requestText = StringReader(context.request.body).readToEnd()
        var ok = false
        var msg = "bad request"
        var nodeId = ""
        try {
            let v = JsonValue.fromStr(requestText)
            if (jsonKindIsObj(v)) {
                let address = jStr(v.asObject(), "address")
                if (address.size > 0) {
                    nodeId = nodeIdFromAddress(address)
                    let maxC = jNum(v.asObject(), "max_concurrency")
                    var mc = maxC
                    if (mc <= 0) {
                        mc = 8
                    }
                    this.pool.addNode(NodeInfo(nodeId, normalizeWorkerBaseUrl(address), maxConcurrency: mc))
                    ok = true
                    msg = "registered"
                } else {
                    msg = "missing address"
                }
            }
        } catch (e: Exception) {
            msg = "${e}"
        }
        let o = JsonObject()
        o.put("success", JsonBool(ok))
        o.put("message", JsonString(msg))
        o.put("node_id", JsonString(nodeId))
        context.responseBuilder
            .status(201u16)
            .header("Content-Type", "application/json")
            .body(o.toJsonString())
    }

    /*
     * DELETE /api/v1/workers：{"address":"host:port"} → 摘除。
     */
    public func handleWorkersDelete(context: HttpContext): Unit {
        let requestText = StringReader(context.request.body).readToEnd()
        var ok = false
        var msg = "bad request"
        try {
            let v = JsonValue.fromStr(requestText)
            if (jsonKindIsObj(v)) {
                let address = jStr(v.asObject(), "address")
                if (address.size > 0) {
                    let nodeId = nodeIdFromAddress(address)
                    match (this.pool.getNode(nodeId)) {
                        case Some(_) =>
                            this.pool.removeNode(nodeId)
                            ok = true
                            msg = "removed"
                        case None =>
                            msg = "worker not found"
                    }
                } else {
                    msg = "missing address"
                }
            }
        } catch (e: Exception) {
            msg = "${e}"
        }
        let o = JsonObject()
        o.put("success", JsonBool(ok))
        o.put("message", JsonString(msg))
        context.responseBuilder
            .header("Content-Type", "application/json")
            .body(o.toJsonString())
    }

    // ---------------- 生命周期 ----------------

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
        this.executor.close()
        this.server.closeGracefully()
    }

    // 测试/CLI 复用：直接注册节点
    public func registerWorker(address: String, maxConcurrency!: Int64 = 8): String {
        let nodeId = nodeIdFromAddress(address)
        this.pool.addNode(NodeInfo(nodeId, normalizeWorkerBaseUrl(address), maxConcurrency: maxConcurrency))
        nodeId
    }
}
