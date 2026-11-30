package ppc_executors

/*
 * 断点续传（M3 / T3.6）。
 *
 * 对齐 Python: src/executors/checkpoint.py。
 *  - makeTaskId：输入+音色 → 稳定任务 ID（SHA-256 前 16 hex）
 *  - TaskStatus：pending/running/completed/failed
 *  - CheckpointTask / CheckpointData：任务级断点
 *  - JSON 持久化（读写往返一致；损坏文件回退空数据——fallback 原则）
 * 路径安全：所有路径必须位于 dataDir 内（对齐 _checkpoint_paths_within）。
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.convert.Parsable
import std.fs.File
import std.fs.Directory
import std.fs.exists
import std.fs.removeIfExists
import std.sync.ReentrantMutex
import stdx.crypto.digest.SHA256

// 任务 ID：输入路径 + 音色 → 稳定 ID
public func makeTaskId(inputFile: String, voice: String): String {
    let sha = SHA256()
    sha.write("${inputFile}|${voice}".toArray())
    let digest = sha.finish()
    var hex = StringBuilder()
    for (i in 0..8) {
        let hi = (Int64(digest[i]) >> 4) & 0xF
        let lo = Int64(digest[i]) & 0xF
        hex.append(hexCh(hi))
        hex.append(hexCh(lo))
    }
    hex.toString()
}

func hexCh(v: Int64): String {
    if (v < 10) {
        "${v}"
    } else {
        let rs = "0123456789abcdef".toRuneArray()
        let sb = StringBuilder()
        sb.append(rs[v])
        sb.toString()
    }
}

public enum TaskStatus {
    | Pending
    | Running
    | Completed
    | Failed

    public func name(): String {
        match (this) {
            case Pending => "pending"
            case Running => "running"
            case Completed => "completed"
            case Failed => "failed"
        }
    }

    public static func fromName(s: String): TaskStatus {
        if (s == "running") {
            return Running
        }
        if (s == "completed") {
            return Completed
        }
        if (s == "failed") {
            return Failed
        }
        Pending
    }
}

public struct CheckpointTask {
    public let taskId: String
    public let inputFile: String
    public let outputFile: String
    public var status: TaskStatus
    public var completedSegments: Int64 = 0
    public var totalSegments: Int64 = 0
    public var error: Option<String> = None
    public var attempts: Int64 = 0

    public init(taskId: String, inputFile: String, outputFile: String,
        status!: TaskStatus = TaskStatus.Pending) {
        this.taskId = taskId
        this.inputFile = inputFile
        this.outputFile = outputFile
        this.status = status
    }
}

/*
 * 断点数据：dataDir 内全部任务的检查点（线程安全）。
 * 文件布局：${dataDir}/checkpoint.json
 */
public class CheckpointData {
    private let mtx = ReentrantMutex()
    private let dataDir: String
    private var tasks = HashMap<String, CheckpointTask>()

    public init(dataDir: String) {
        this.dataDir = dataDir
        load()
    }

    private func filePath(): String {
        "${dataDir}/checkpoint.json"
    }

    // 注册/更新任务
    public func upsert(task: CheckpointTask): Unit {
        synchronized(mtx) {
            tasks.add(task.taskId, task)
        }
    }

    public func get(taskId: String): Option<CheckpointTask> {
        synchronized(mtx) {
            match (tasks.get(taskId)) {
                case Some(t) => Some(t)
                case None => None
            }
        }
    }

    // 已完成任务直接跳过（断点续传核心判定）
    public func isCompleted(taskId: String): Bool {
        synchronized(mtx) {
            match (tasks.get(taskId)) {
                case Some(t) => match (t.status) {
                        case TaskStatus.Completed => true
                        case _ => false
                    }
                case None => false
            }
        }
    }

    // 推进段进度
    public func advanceSegment(taskId: String): Unit {
        synchronized(mtx) {
            match (tasks.get(taskId)) {
                case Some(t0) =>
                    var t = t0
                    t.completedSegments += 1
                    t.status = TaskStatus.Running
                    tasks.add(taskId, t)
                case None => ()
            }
        }
    }

    public func markCompleted(taskId: String): Unit {
        synchronized(mtx) {
            match (tasks.get(taskId)) {
                case Some(t0) =>
                    var t = t0
                    t.status = TaskStatus.Completed
                    tasks.add(taskId, t)
                case None => ()
            }
        }
    }

    public func markFailed(taskId: String, error: String): Unit {
        synchronized(mtx) {
            match (tasks.get(taskId)) {
                case Some(t0) =>
                    var t = t0
                    t.status = TaskStatus.Failed
                    t.error = Some(error)
                    tasks.add(taskId, t)
                case None => ()
            }
        }
    }

    public func remove(taskId: String): Unit {
        synchronized(mtx) {
            tasks.remove(taskId)
        }
    }

    public func size(): Int64 {
        synchronized(mtx) {
            tasks.size
        }
    }

    // 统计 (total, completed, failed, pending+running)
    public func stats(): (Int64, Int64, Int64, Int64) {
        synchronized(mtx) {
            var c = 0
            var f = 0
            var o = 0
            for ((_, t) in tasks) {
                match (t.status) {
                    case TaskStatus.Completed => c += 1
                    case TaskStatus.Failed => f += 1
                    case _ => o += 1
                }
            }
            (tasks.size, c, f, o)
        }
    }

    // ============================ JSON 持久化 ============================

    public func save(): Unit {
        synchronized(mtx) {
            Directory.create(dataDir, recursive: true)
            var sb = StringBuilder()
            sb.append("{\"tasks\":[")
            var first = true
            for ((_, t) in tasks) {
                if (!first) {
                    sb.append(",")
                }
                sb.append("{\"id\":")
                sb.append(jq(t.taskId))
                sb.append(",\"in\":")
                sb.append(jq(t.inputFile))
                sb.append(",\"out\":")
                sb.append(jq(t.outputFile))
                sb.append(",\"st\":")
                sb.append(jq(t.status.name()))
                sb.append(",\"seg\":${t.completedSegments},\"tot\":${t.totalSegments},\"att\":${t.attempts}")
                match (t.error) {
                    case Some(e) =>
                        sb.append(",\"err\":")
                        sb.append(jq(e))
                    case None => ()
                }
                sb.append("}")
                first = false
            }
            sb.append("]}")
            removeIfExists(filePath())
            let f = File.create(filePath())
            try {
                f.write(sb.toString().toArray())
            } finally {
                f.close()
            }
        }
    }

    func load(): Unit {
        let path = filePath()
        if (!exists(path)) {
            return
        }
        let text = match (readFileSafe(path)) {
            case Some(t) => t
            case None => return // 损坏 → 回退空数据
        }
        // 轻量行式解析（同 timeout_history 风格）
        var idx = 0
        while (true) {
            let start = text.indexOf("{\"id\":", idx)
            if (start.isNone()) {
                break
            }
            let s = start.getOrThrow()
            let end = text.indexOf("}", s)
            if (end.isNone()) {
                break
            }
            let obj = text[(s + 1)..end.getOrThrow()]
            let idF = js(obj, "id")
            let inF = js(obj, "in")
            let outF = js(obj, "out")
            let stF = js(obj, "st")
            if (idF.isSome() && inF.isSome() && outF.isSome() && stF.isSome()) {
                var task = CheckpointTask(idF.getOrThrow(), inF.getOrThrow(), outF.getOrThrow(),
                    status: TaskStatus.fromName(stF.getOrThrow()))
                match (jn(obj, "seg")) {
                    case Some(v) => task.completedSegments = v
                    case None => ()
                }
                match (jn(obj, "tot")) {
                    case Some(v) => task.totalSegments = v
                    case None => ()
                }
                match (jn(obj, "att")) {
                    case Some(v) => task.attempts = v
                    case None => ()
                }
                match (js(obj, "err")) {
                    case Some(e) => task.error = Some(e)
                    case None => ()
                }
                tasks.add(task.taskId, task)
            }
            idx = end.getOrThrow() + 1
        }
    }
}

func readFileSafe(path: String): Option<String> {
    try {
        return Some(String.fromUtf8(File.readFrom(path)))
    } catch (_: Exception) {
        return None
    }
}

func jq(s: String): String {
    let e = s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")
    "\"${e}\""
}

func js(obj: String, key: String): Option<String> {
    let marker = "\"${key}\":\""
    match (obj.indexOf(marker)) {
        case Some(i) =>
            let rs = obj.toRuneArray()
            var sb = StringBuilder()
            var j = i + marker.size
            while (j < rs.size && rs[j] != r'"') {
                sb.append(rs[j])
                j += 1
            }
            Some(sb.toString())
        case None => None
    }
}

func jn(obj: String, key: String): Option<Int64> {
    let marker = "\"${key}\":"
    match (obj.indexOf(marker)) {
        case Some(i) =>
            let rs = obj.toRuneArray()
            var sb = StringBuilder()
            var j = i + marker.size
            while (j < rs.size && rs[j] >= r'0' && rs[j] <= r'9') {
                sb.append(rs[j])
                j += 1
            }
            if (sb.toString().size > 0) {
                return Some(Int64.parse(sb.toString()))
            }
            None
        case None => None
    }
}
