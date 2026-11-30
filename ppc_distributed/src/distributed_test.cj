package ppc_distributed

import std.collection.ArrayList
import std.collection.HashSet
import std.io.StringReader
import std.sync.{ReentrantMutex, AtomicInt64, SyncCounter}
import stdx.encoding.json.{JsonValue, JsonKind, JsonObject, JsonString, JsonInt, JsonBool}
import stdx.log.NoopLogger
import stdx.net.http.*
import std.unittest.*
import std.unittest.testmacro

/*
 * ppc_distributed 单元测试：任务队列 / 节点池健康状态机 / 负载均衡 /
 * 调度器重试 / 本机 HTTP 节点服务往返。
 */

func assertD(cond: Bool, msg: String): Unit {
    if (!cond) {
        throw IllegalArgumentException("断言失败: ${msg}")
    }
}

@Test
func testTaskQueue(): Unit {
    let q = TaskQueue()
    let t1 = TaskAssignment("t1", "第一段文本", "v1", "+0%", "/out/1.mp3")
    let t2 = TaskAssignment("t2", "第二段文本", "v1", "+0%", "/out/2.mp3")
    assertD(q.add(t1), "入队 1")
    assertD(!q.add(t1), "重复 ID 拒绝")
    assertD(q.add(t2), "入队 2")
    assertD(q.size() == 2, "容量 2")
    // FIFO
    match (q.takeNext()) {
        case Some(t) => assertD(t.taskId == "t1", "FIFO 先 t1")
        case None => assertD(false, "应取到")
    }
    // t1 标 Running → 跳过取 t2
    t1.status = DistTaskStatus.Running
    match (q.takeNext()) {
        case Some(t) => assertD(t.taskId == "t2", "跳过 Running")
        case None => assertD(false, "应取到")
    }
    // t1 改 Retrying → 可再取
    t1.status = DistTaskStatus.Retrying
    match (q.takeNext()) {
        case Some(t) => assertD(t.taskId == "t1", "Retrying 可取")
        case None => assertD(false, "应取到")
    }
    // 全部完成后队列为空
    t1.status = DistTaskStatus.Completed
    t2.status = DistTaskStatus.Completed
    assertD(q.takeNext().isNone(), "无待处理")
    let (c, f, p) = q.stats()
    assertD(c == 2 && f == 0 && p == 0, "统计: ${c}/${f}/${p}")
}

@Test
func testTaskTruncate(): Unit {
    let long = "很长的文本".repeatStrD(20)
    let t = TaskAssignment("id", long, "v", "+0%", "/o.mp3")
    let shown = t.truncatedText()
    assertD(shown.toRuneArray().size == 53, "50 + 省略号: ${shown.toRuneArray().size}")
    assertD(shown.endsWith("..."), "省略号结尾")
    let t2 = TaskAssignment("id", "短", "v", "+0%", "/o.mp3")
    assertD(t2.truncatedText() == "短", "短文本原样")
}

@Test
func testNodePoolHealthStateMachine(): Unit {
    let pool = NodePool(unhealthyThreshold: 3)
    let n1 = NodeInfo("node-1", "http://127.0.0.1:9001")
    let n2 = NodeInfo("node-2", "http://127.0.0.1:9002")
    pool.addNode(n1)
    pool.addNode(n2)
    assertD(pool.availableNodes().size == 2, "初始都在线")
    // n1 持续失败 2 次 → 仍在线
    pool.checkAll({
        n: NodeInfo => n.nodeId != "node-1"
    })
    pool.checkAll({
        n: NodeInfo => n.nodeId != "node-1"
    })
    assertD(n1.isOnlineCheck(), "2 次失败仍在线: ${n1.status.value()}")
    // 第 3 次失败 → Unhealthy
    pool.checkAll({
        n: NodeInfo => n.nodeId != "node-1"
    })
    assertD(!n1.isOnlineCheck() && n1.status.value() == "unhealthy", "3 次失败转 Unhealthy")
    assertD(pool.availableNodes().size == 1, "只剩 node-2")
    // 恢复：1 次成功 → Online + 计数清零
    pool.checkAll({
        n: NodeInfo => true
    })
    assertD(n1.isOnlineCheck(), "恢复在线")
    assertD(pool.availableNodes().size == 2, "全部可用")
    // 容量满 → 不可用
    n1.currentConcurrency = n1.maxConcurrency
    assertD(!n1.isAvailable(), "容量满不可用")
    // 移除
    pool.removeNode("node-1")
    assertD(pool.allNodes().size == 1, "移除后 1 个")
}

@Test
func testLoadBalancerStrategies(): Unit {
    let a = NodeInfo("a", "http://a")
    let b = NodeInfo("b", "http://b")
    let c = NodeInfo("c", "http://c")
    // round_robin：确定性轮询
    let rr = LoadBalancer(strategy: BalanceStrategy.RoundRobin)
    let nodes = ArrayList<NodeInfo>()
    nodes.add(a)
    nodes.add(b)
    nodes.add(c)
    let picks = ArrayList<String>()
    for (_ in 0..6) {
        match (rr.select(nodes)) {
            case Some(n) => picks.add(n.nodeId)
            case None => assertD(false, "应选到")
        }
    }
    // 顺序 a b c a b c（availableNodes 已按名排序）
    assertD(picks[0] == "a" && picks[1] == "b" && picks[2] == "c" &&
        picks[3] == "a" && picks[4] == "b" && picks[5] == "c", "轮询顺序: ${picks}")
    // least_connections：并发最小者
    a.currentConcurrency = 5
    b.currentConcurrency = 1
    c.currentConcurrency = 3
    let lc = LoadBalancer(strategy: BalanceStrategy.LeastConnections)
    match (lc.select(nodes)) {
        case Some(n) => assertD(n.nodeId == "b", "最少连接选 b")
        case None => assertD(false, "应选到")
    }
    // best_response_time：有统计者优先；全无统计 → 轮询兜底
    let brt = LoadBalancer(strategy: BalanceStrategy.BestResponseTime)
    match (brt.select(nodes)) {
        case Some(n) => assertD(n.nodeId == "a", "无统计轮询兜底")
        case None => assertD(false, "应选到")
    }
    b.avgResponseTime = 0.12
    c.avgResponseTime = 0.34
    match (brt.select(nodes)) {
        case Some(n) => assertD(n.nodeId == "b", "最快响应选 b")
        case None => assertD(false, "应选到")
    }
    // 空列表
    assertD(rr.select(ArrayList<NodeInfo>()).isNone(), "空列表 None")
}

@Test
func testSchedulerRetryAndComplete(): Unit {
    let pool = NodePool()
    let node = NodeInfo("n1", "http://n1")
    pool.addNode(node)
    let scheduler = DistributedScheduler(pool, maxRetries: 3)
    let t1 = TaskAssignment("t1", "文本", "v", "+0%", "/out.mp3")
    assertD(scheduler.submit(t1), "提交")
    // 第一次执行失败 → Retrying（闭包不能捕获可变局部 → AtomicInt64）
    let attempts = AtomicInt64(0)
    var processed = scheduler.scheduleRound({
        _: TaskAssignment, _: NodeInfo =>
            attempts.fetchAdd(1)
            (false, 0.1, Some("暂时失败"))
    })
    assertD(processed == 1, "处理 1")
    assertD(t1.status.value() == "retrying", "转 Retrying: ${t1.status.value()}")
    assertD(t1.attempts == 1, "尝试 1 次")
    // 重试成功
    processed = scheduler.scheduleRound({
        _: TaskAssignment, _: NodeInfo =>
            attempts.fetchAdd(1)
            (true, 0.2, None)
    })
    assertD(processed == 1, "重试处理 1")
    assertD(t1.status.value() == "completed", "完成")
    assertD(attempts.load() == 2, "共 2 次执行")
    // 重试用尽 → Failed
    let t2 = TaskAssignment("t2", "文本", "v", "+0%", "/out2.mp3")
    scheduler.submit(t2)
    var tries = 0
    while (tries < 10) {
        let n = scheduler.scheduleRound({
            _: TaskAssignment, _: NodeInfo => (false, 0.05, Some("永久失败"))
        })
        tries += 1
        if (n == 0) {
            break
        }
    }
    assertD(t2.status.value() == "failed", "重试用尽转 Failed: ${t2.status.value()}")
    assertD(t2.attempts == 3, "尝试 3 次: ${t2.attempts}")
    // 无可用节点 → 任务回 Retrying
    let t3 = TaskAssignment("t3", "文本", "v", "+0%", "/out3.mp3")
    scheduler.submit(t3)
    node.status = NodeStatus.Unhealthy
    let n3 = scheduler.scheduleRound({
        _: TaskAssignment, _: NodeInfo => (true, 0.0, None)
    })
    assertD(n3 == 0, "无节点 0 处理")
    assertD(t3.status.value() == "retrying", "回 Retrying")
}

@Test
func testNodeServerHttpRoundtrip(): Unit {
    // 真实本机 HTTP 往返：节点服务 + 健康检查器
    let node = NodeServer(converter: {
        task: TaskAssignment =>
            if (task.text.size > 0) {
                (true, None)
            } else {
                (false, Some("empty text"))
            }
    })
    let port = node.start()
    assertD(port > 0, "监听端口: ${port}")
    // 健康检查（初始全 0）
    let checker = HttpNodeHealthChecker()
    let info = NodeInfo("local", "http://127.0.0.1:${port}")
    try {
        assertD(checker.checkNode(info), "健康检查通过")
        assertD(info.totalRequests == 0, "初始 0 请求")
        // convert 成功
        let client = ClientBuilder().noProxy().logger(NoopLogger()).build()
        try {
            let req = HttpRequestBuilder()
                .post()
                .url("http://127.0.0.1:${port}/api/v1/convert")
                .header("Content-Type", "application/json")
                .header("Connection", "close")
                .body("{\"text\":\"你好世界\",\"voice\":\"zh-CN-XiaoxiaoNeural\",\"output_path\":\"/tmp/x.mp3\"}")
                .build()
            let resp = client.send(req)
            assertD(resp.status == 200u16, "200")
            let text = StringReader(resp.body).readToEnd()
            let v = JsonValue.fromStr(text)
            assertD(jsonKindIsObj(v), "JSON 响应")
            let obj = v.asObject()
            match (obj.get("success")) {
                case Some(s) =>
                    match (s.kind()) {
                        case JsonKind.JsBool =>
                            assertD(s.asBool().getValue(), "成功")
                        case _ => assertD(false, "success 应为 bool")
                    }
                case None => assertD(false, "缺 success")
            }
            // 空文本 → 失败
            let req2 = HttpRequestBuilder()
                .post()
                .url("http://127.0.0.1:${port}/api/v1/convert")
                .header("Content-Type", "application/json")
                .header("Connection", "close")
                .body("{\"text\":\"\"}")
                .build()
            let resp2 = client.send(req2)
            let text2 = StringReader(resp2.body).readToEnd()
            assertD(text2.contains("\"success\":false") || text2.contains("\"error\""), "空文本失败: ${text2}")
            // 非法 JSON → 失败但不崩
            let req3 = HttpRequestBuilder()
                .post()
                .url("http://127.0.0.1:${port}/api/v1/convert")
                .header("Content-Type", "application/json")
                .header("Connection", "close")
                .body("not-json")
                .build()
            let resp3 = client.send(req3)
            assertD(resp3.status == 200u16, "坏请求仍 200")
        } finally {
            client.close()
        }
        // 健康检查回填统计
        assertD(checker.checkNode(info), "再次健康检查")
        assertD(info.totalRequests == 3, "统计回填: ${info.totalRequests}")
        assertD(info.successfulRequests + info.failedRequests == 3, "成功+失败=总数")
    } finally {
        checker.close()
        node.stop()
    }
}


func jsonBoolOf(t: String, key: String): Bool {
    let v = JsonValue.fromStr(t)
    match (v.kind()) {
        case JsonKind.JsObject =>
            match (v.asObject().get(key)) {
                case Some(b) =>
                    match (b.kind()) {
                        case JsonKind.JsBool => b.asBool().getValue()
                        case _ => false
                    }
                case None => false
            }
        case _ => false
    }
}

func jsonIntOf(t: String, key: String): Int64 {
    let v = JsonValue.fromStr(t)
    match (v.kind()) {
        case JsonKind.JsObject =>
            match (v.asObject().get(key)) {
                case Some(b) =>
                    match (b.kind()) {
                        case JsonKind.JsInt => b.asInt().getValue()
                        case _ => 0
                    }
                case None => 0
            }
        case _ => 0
    }
}

extend String {
    func repeatStrD(n: Int64): String {
        var sb = StringBuilder()
        for (_ in 0..n) {
            sb.append(this)
        }
        sb.toString()
    }
}

// ============================ master.cj ============================

@Test
func testNormalizeWorkerBaseUrl(): Unit {
    assertD(normalizeWorkerBaseUrl("192.168.1.5:8000") == "http://192.168.1.5:8000", "host:port")
    assertD(normalizeWorkerBaseUrl("http://192.168.1.5:8000") == "http://192.168.1.5:8000", "http 前缀")
    assertD(normalizeWorkerBaseUrl("https://node.example.com:9000/") == "http://node.example.com:9000", "https+尾斜杠")
    assertD(normalizeWorkerBaseUrl("10.0.0.2") == "http://10.0.0.2:8000", "缺端口默认 8000")
    assertD(nodeIdFromAddress("10.0.0.2:8000") == "10.0.0.2-8000", "节点 ID")
}

@Test
func testMasterConvertLocalFallback(): Unit {
    // 无 worker + localFallback + 本地转换器 → 本机兜底（对齐 MasterUnit 语义）
    let master = MasterServer(localFallback: true, localConverter: Some({
        task: TaskAssignment =>
            if (task.voice.size > 0) {
                (true, None)
            } else {
                (false, Some("no voice"))
            }
    }))
    let port = master.start()
    try {
        let client = ClientBuilder().noProxy().logger(NoopLogger()).build()
        try {
            let req = HttpRequestBuilder()
                .post()
                .url("http://127.0.0.1:${port}/api/v1/convert")
                .header("Content-Type", "application/json")
                .header("Connection", "close")
                .body("{\"text\":\"你好\",\"voice\":\"zh-CN-XiaoxiaoNeural\"}")
                .build()
            let resp = client.send(req)
            let text = StringReader(resp.body).readToEnd()
            assertD(jsonBoolOf(text, "success"), "本地兜底成功: ${text}")
            assertD(jsonIntOf(text, "total") == 1, "total=1")
            assertD(jsonIntOf(text, "completed") == 1, "completed=1")
            // 无兜底时 → No workers available
            let master2 = MasterServer(localFallback: false)
            let port2 = master2.start()
            try {
                let req2 = HttpRequestBuilder()
                    .post()
                    .url("http://127.0.0.1:${port2}/api/v1/convert")
                    .header("Content-Type", "application/json")
                    .header("Connection", "close")
                    .body("{\"text\":\"你好\",\"voice\":\"v\"}")
                    .build()
                let resp2 = client.send(req2)
                let text2 = StringReader(resp2.body).readToEnd()
                assertD(!jsonBoolOf(text2, "success"), "无 worker 失败")
                assertD(text2.contains("No workers available"), "错误信息: ${text2}")
            } finally {
                master2.stop()
            }
        } finally {
            client.close()
        }
    } finally {
        master.stop()
    }
}

@Test
func testMasterWorkerRegistrationAndForward(): Unit {
    // 起真实节点 → 主控注册 → 分发 convert → 统计聚合 → DELETE 摘除
    let node = NodeServer(nodeId: "worker-a", converter: {
        task: TaskAssignment =>
            if (task.text == "坏文本") {
                (false, Some("synth failed"))
            } else {
                (true, None)
            }
    })
    let nodePort = node.start()
    let master = MasterServer(localFallback: false)
    let mPort = master.start()
    try {
        let client = ClientBuilder().noProxy().logger(NoopLogger()).build()
        try {
            // 注册 worker（POST /workers）
            let reg = HttpRequestBuilder()
                .post()
                .url("http://127.0.0.1:${mPort}/api/v1/workers")
                .header("Content-Type", "application/json")
                .header("Connection", "close")
                .body("{\"address\":\"127.0.0.1:${nodePort}\"}")
                .build()
            let regResp = client.send(reg)
            assertD(regResp.status == 201u16, "注册 201: ${regResp.status}")
            let regText = StringReader(regResp.body).readToEnd()
            assertD(jsonBoolOf(regText, "success"), "注册成功: ${regText}")
            // 经主控分发（成功路径）
            let conv = HttpRequestBuilder()
                .post()
                .url("http://127.0.0.1:${mPort}/api/v1/convert")
                .header("Content-Type", "application/json")
                .header("Connection", "close")
                .body("{\"text\":\"经主控分发\",\"voice\":\"zh-CN-XiaoxiaoNeural\"}")
                .build()
            let convResp = client.send(conv)
            let convText = StringReader(convResp.body).readToEnd()
            assertD(jsonBoolOf(convText, "success"), "分发成功: ${convText}")
            assertD(jsonIntOf(convText, "completed") == 1, "完成 1")
            // stats 聚合
            let st = HttpRequestBuilder()
                .get()
                .url("http://127.0.0.1:${mPort}/api/v1/stats")
                .header("Connection", "close")
                .build()
            let stResp = client.send(st)
            let stText = StringReader(stResp.body).readToEnd()
            assertD(stText.contains("master"), "master 角色")
            assertD(stText.contains("127.0.0.1-${nodePort}"), "节点在列")
            assertD(stText.contains("scheduled"), "调度字段")
            // DELETE 摘除
            let del = HttpRequestBuilder()
                .delete()
                .url("http://127.0.0.1:${mPort}/api/v1/workers")
                .header("Content-Type", "application/json")
                .header("Connection", "close")
                .body("{\"address\":\"127.0.0.1:${nodePort}\"}")
                .build()
            let delResp = client.send(del)
            let delText = StringReader(delResp.body).readToEnd()
            assertD(jsonBoolOf(delText, "success"), "摘除成功: ${delText}")
            // 摘除后 health 为 0 worker
            let h = HttpRequestBuilder()
                .get()
                .url("http://127.0.0.1:${mPort}/api/v1/health")
                .header("Connection", "close")
                .build()
            let hResp = client.send(h)
            let hText = StringReader(hResp.body).readToEnd()
            assertD(jsonIntOf(hText, "workers") == 0, "无 worker: ${hText}")
        } finally {
            client.close()
        }
    } finally {
        master.stop()
        node.stop()
    }
}
