package ppc_distributed

/*
 * 分布式任务与节点核心（对齐 Python src/distributed/{task_queue,node_pool,
 * load_balancer,health_checker,scheduler}.py 的核心语义）。
 *
 * 任务状态机 / 节点池与健康状态迁移 / 三种负载均衡策略 / 调度器。
 * HTTP 层在 server.cj（stdx.net.http），本文件全部为可离线测试的内存逻辑。
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.collection.HashSet
import std.sync.{ReentrantMutex, AtomicInt64}

// ============================ 任务 ============================

public enum DistTaskStatus {
    | Pending | Running | Completed | Failed | Retrying

    public func value(): String {
        match (this) {
            case Pending => "pending"
            case Running => "running"
            case Completed => "completed"
            case Failed => "failed"
            case Retrying => "retrying"
        }
    }
}

public class TaskAssignment {
    public let taskId: String
    public let text: String
    public let voice: String
    public let rate: String
    public let outputPath: String
    public var status: DistTaskStatus
    public var assignedNode: Option<String> = None
    public var attempts: Int64 = 0
    public var error: Option<String> = None
    public var duration: Float64 = 0.0

    public init(taskId: String, text: String, voice: String, rate: String, outputPath: String) {
        this.taskId = taskId
        this.text = text
        this.voice = voice
        this.rate = rate
        this.outputPath = outputPath
        this.status = DistTaskStatus.Pending
    }

    // 展示用截断文本（对齐 Python _truncate_text）
    public func truncatedText(maxLength!: Int64 = 50): String {
        let rs = this.text.toRuneArray()
        if (Int64(rs.size) <= maxLength) {
            return this.text
        }
        var sb = StringBuilder()
        for (i in 0..maxLength) {
            sb.append(rs[i])
        }
        sb.append("...")
        sb.toString()
    }
}

/*
 * 任务注册表 + 待执行队列 + 计数器（对齐 TaskQueue）。
 * add 返回是否受理（重复 ID 拒绝）。
 */
public class TaskQueue {
    private let tasks = HashMap<String, TaskAssignment>()
    private let order = ArrayList<String>() // 入队顺序
    private let mtx = ReentrantMutex()

    public func add(task: TaskAssignment): Bool {
        this.mtx.lock()
        try {
            if (this.tasks.contains(task.taskId)) {
                return false
            }
            this.tasks.add(task.taskId, task)
            this.order.add(task.taskId)
            true
        } finally {
            this.mtx.unlock()
        }
    }

    public func get(taskId: String): Option<TaskAssignment> {
        this.mtx.lock()
        try {
            match (this.tasks.get(taskId)) {
                case Some(t) => Some(t)
                case None => Option<TaskAssignment>.None
            }
        } finally {
            this.mtx.unlock()
        }
    }

    /*
     * 取下一个待处理任务（FIFO 扫描，不摘除——Retrying 任务回到可取状态）。
     * exclude：本轮已处理过的任务 ID（防同轮重复）。
     */
    public func takeNext(exclude!: HashSet<String> = HashSet<String>()): Option<TaskAssignment> {
        this.mtx.lock()
        try {
            for (id in this.order) {
                if (exclude.contains(id)) {
                    continue
                }
                match (this.tasks.get(id)) {
                    case Some(t) =>
                        match (t.status) {
                            case DistTaskStatus.Pending | DistTaskStatus.Retrying =>
                                return Some(t)
                            case _ => continue
                        }
                    case None => continue
                }
            }
            Option<TaskAssignment>.None
        } finally {
            this.mtx.unlock()
        }
    }

    public func size(): Int64 {
        this.mtx.lock()
        try {
            Int64(this.tasks.size)
        } finally {
            this.mtx.unlock()
        }
    }

    // 统计（completed/failed/pending/running/retrying）
    public func stats(): (Int64, Int64, Int64) {
        var completed = 0
        var failed = 0
        var pending = 0
        this.mtx.lock()
        try {
            for ((_, t) in this.tasks) {
                match (t.status) {
                    case DistTaskStatus.Completed => completed += 1
                    case DistTaskStatus.Failed => failed += 1
                    case _ => pending += 1
                }
            }
        } finally {
            this.mtx.unlock()
        }
        (completed, failed, pending)
    }
}

// ============================ 节点 ============================

public enum NodeStatus {
    | Online | Offline | Unhealthy

    public func value(): String {
        match (this) {
            case Online => "online"
            case Offline => "offline"
            case Unhealthy => "unhealthy"
        }
    }
}

public class NodeInfo {
    public let nodeId: String
    public let baseUrl: String
    public var status: NodeStatus
    public var currentConcurrency: Int64 = 0
    public var maxConcurrency: Int64 = 8
    public var totalRequests: Int64 = 0
    public var successfulRequests: Int64 = 0
    public var failedRequests: Int64 = 0
    public var avgResponseTime: Float64 = 0.0

    public init(nodeId: String, baseUrl: String, maxConcurrency!: Int64 = 8) {
        this.nodeId = nodeId
        this.baseUrl = baseUrl
        this.status = NodeStatus.Online
        this.maxConcurrency = maxConcurrency
    }

    public func isAvailable(): Bool {
        this.isOnlineCheck() && this.currentConcurrency < this.maxConcurrency
    }

    func isOnlineCheck(): Bool {
        this.status.value() == "online"
    }

    public func successRate(): Float64 {
        if (this.totalRequests == 0) {
            return 0.0
        }
        Float64(this.successfulRequests) / Float64(this.totalRequests)
    }
}

/*
 * 节点池 + 健康检查状态机（对齐 NodePool + HealthChecker）。
 * 单节点检查函数注入（HTTP 或测试桩）；连续失败达阈值 → Unhealthy。
 */
public class NodePool {
    private let nodes = HashMap<String, NodeInfo>()
    private let failureCounts = HashMap<String, Int64>()
    private let mtx = ReentrantMutex()
    private let unhealthyThreshold: Int64

    public init(unhealthyThreshold!: Int64 = 3) {
        this.unhealthyThreshold = unhealthyThreshold
    }

    public func addNode(node: NodeInfo): Unit {
        this.mtx.lock()
        try {
            this.nodes.add(node.nodeId, node)
        } finally {
            this.mtx.unlock()
        }
    }

    public func removeNode(nodeId: String): Unit {
        this.mtx.lock()
        try {
            this.nodes.remove(nodeId)
            this.failureCounts.remove(nodeId)
        } finally {
            this.mtx.unlock()
        }
    }

    public func getNode(nodeId: String): Option<NodeInfo> {
        this.mtx.lock()
        try {
            match (this.nodes.get(nodeId)) {
                case Some(n) => Some(n)
                case None => Option<NodeInfo>.None
            }
        } finally {
            this.mtx.unlock()
        }
    }

    public func allNodes(): ArrayList<NodeInfo> {
        this.mtx.lock()
        try {
            let out = ArrayList<NodeInfo>()
            for ((_, n) in this.nodes) {
                out.add(n)
            }
            out
        } finally {
            this.mtx.unlock()
        }
    }

    public func availableNodes(): ArrayList<NodeInfo> {
        let out = ArrayList<NodeInfo>()
        this.mtx.lock()
        try {
            for ((_, n) in this.nodes) {
                if (n.isAvailable()) {
                    out.add(n)
                }
            }
        } finally {
            this.mtx.unlock()
        }
        // 按名排序保证确定性
        sortNodes(out)
        out
    }

    /*
     * 健康检查（对齐 HealthChecker.check_all 状态迁移）：
     * 成功 → Online + 清零失败计数；失败 → 计数 +1，达阈值 → Unhealthy。
     */
    public func checkAll(checkNode: (NodeInfo) -> Bool): Unit {
        let snapshot = this.allNodes()
        for (n in snapshot) {
            let ok = checkNode(n)
            this.mtx.lock()
            try {
                if (ok) {
                    n.status = NodeStatus.Online
                    this.failureCounts.add(n.nodeId, 0)
                } else {
                    var count = 1
                    match (this.failureCounts.get(n.nodeId)) {
                        case Some(c) => count = c + 1
                        case None => count = 1
                    }
                    this.failureCounts.add(n.nodeId, count)
                    if (count >= this.unhealthyThreshold) {
                        n.status = NodeStatus.Unhealthy
                    }
                }
            } finally {
                this.mtx.unlock()
            }
        }
    }
}

func sortNodes(list: ArrayList<NodeInfo>): Unit {
    var i = 1
    while (i < list.size) {
        var j = i
        while (j > 0 && list[j - 1].nodeId > list[j].nodeId) {
            let tmp = list[j - 1]
            list[j - 1] = list[j]
            list[j] = tmp
            j -= 1
        }
        i += 1
    }
}

// ============================ 负载均衡 ============================

public enum BalanceStrategy {
    | RoundRobin | LeastConnections | BestResponseTime

    public func value(): String {
        match (this) {
            case RoundRobin => "round_robin"
            case LeastConnections => "least_connections"
            case BestResponseTime => "best_response_time"
        }
    }
}

/*
 * 负载均衡器（对齐 LoadBalancer 策略注册表）。
 * - round_robin：按序轮询（确定性）
 * - least_connections：当前并发最小
 * - best_response_time：平均响应时间最小（无统计视为无穷大）
 */
public class LoadBalancer {
    private let strategy: BalanceStrategy
    private let rrIndex = AtomicInt64(0)

    public init(strategy!: BalanceStrategy = BalanceStrategy.RoundRobin) {
        this.strategy = strategy
    }

    public func select(availableNodes: ArrayList<NodeInfo>): Option<NodeInfo> {
        if (availableNodes.size == 0) {
            return Option<NodeInfo>.None
        }
        match (this.strategy) {
            case RoundRobin =>
                let idx = this.rrIndex.fetchAdd(1)
                Some(availableNodes[Int64(idx % availableNodes.size)])
            case LeastConnections =>
                var best = availableNodes[0]
                for (n in availableNodes) {
                    if (n.currentConcurrency < best.currentConcurrency) {
                        best = n
                    }
                }
                Some(best)
            case BestResponseTime =>
                var best: Option<NodeInfo> = None
                var bestTime = 1e18
                for (n in availableNodes) {
                    if (n.avgResponseTime > 0.0 && n.avgResponseTime < bestTime) {
                        bestTime = n.avgResponseTime
                        best = Some(n)
                    }
                }
                match (best) {
                    case Some(n) => Some(n)
                    // 全部无统计 → 轮询兜底（fallback 原则）
                    case None =>
                        let idx = this.rrIndex.fetchAdd(1)
                        Some(availableNodes[Int64(idx % availableNodes.size)])
                }
        }
    }
}

// ============================ 调度器 ============================

/*
 * 分布式调度器（对齐 DistributedScheduler 的单线程语义）：
 * take → 选节点 → 标记 Running → 执行回调（注入：成功/失败路径）→
 * 失败重试计数（attempts < maxRetries → Retrying 回队列）。
 */
public class DistributedScheduler {
    private let queue = TaskQueue()
    private let pool: NodePool
    private let balancer: LoadBalancer
    private let maxRetries: Int64
    private let mtx = ReentrantMutex()
    public let scheduledCount = AtomicInt64(0)

    public init(pool: NodePool, balancer!: LoadBalancer = LoadBalancer(), maxRetries!: Int64 = 3) {
        this.pool = pool
        this.balancer = balancer
        this.maxRetries = maxRetries
    }

    public func submit(task: TaskAssignment): Bool {
        this.queue.add(task)
    }

    public func taskCount(): Int64 {
        this.queue.size()
    }

    public func getTask(taskId: String): Option<TaskAssignment> {
        this.queue.get(taskId)
    }

    /*
     * 调度一批：对每个待处理任务选节点并执行。
     * execute 返回 (成功, 耗时秒, 错误信息)。
     * 返回本轮处理数。
     */
    public func scheduleRound(execute: (TaskAssignment, NodeInfo) -> (Bool, Float64, Option<String>)): Int64 {
        var processed: Int64 = 0
        let roundSeen = HashSet<String>()
        while (true) {
            let taskOpt = this.queue.takeNext(exclude: roundSeen)
            if (taskOpt.isNone()) {
                break
            }
            let task = taskOpt.getOrThrow()
            roundSeen.add(task.taskId)
            let nodes = this.pool.availableNodes()
            match (this.balancer.select(nodes)) {
                case None =>
                    // 无可用节点：任务回 Retrying，结束本轮
                    task.status = DistTaskStatus.Retrying
                    break
                case Some(node) =>
                    task.status = DistTaskStatus.Running
                    task.attempts += 1
                    task.assignedNode = Some(node.nodeId)
                    node.currentConcurrency += 1
                    node.totalRequests += 1
                    let (ok, dur, err) = execute(task, node)
                    node.currentConcurrency -= 1
                    task.duration = dur
                    this.scheduledCount.fetchAdd(1)
                    processed += 1
                    if (ok) {
                        task.status = DistTaskStatus.Completed
                        task.error = None
                        node.successfulRequests += 1
                    } else {
                        node.failedRequests += 1
                        if (task.attempts < this.maxRetries) {
                            task.status = DistTaskStatus.Retrying
                            task.error = err
                        } else {
                            task.status = DistTaskStatus.Failed
                            task.error = err
                        }
                    }
            }
        }
        processed
    }

    // 汇总统计
    public func stats(): (Int64, Int64, Int64) {
        this.queue.stats()
    }
}
