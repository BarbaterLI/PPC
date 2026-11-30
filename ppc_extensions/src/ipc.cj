package ppc_extensions

/*
 * 扩展 IPC（M5 / T5.2）。
 *
 * 对齐 Python: src/extensions/ipc/（messages/protocol/transports/client/server）。
 *  - IPCRequest/IPCResponse：JSON 行协议（{"id","action","data"} /
 *    {"id","status","result","error"}）
 *  - 端口派生与 Python 完全一致（h*31 稳定哈希 → 2048-49051，避开动态端口池）
 *  - IPCServer：回环 TCP accept 循环 + 行分隔分发 + identity 校验
 *  - IPCClient：惰性连接 + 请求-响应配对（id 匹配）
 *  - Windows 命名管道传输不适用（Linux 宿主）；socket 即主传输
 */

import std.collection.ArrayList
import std.net.IPSocketAddress
import std.net.TcpServerSocket
import std.net.TcpSocket
import std.sync.ReentrantMutex
import std.sync.AtomicBool
import stdx.encoding.json.JsonValue
import stdx.encoding.json.JsonKind

public class IPCError <: Exception {
    public init(msg: String) {
        super(msg)
    }
}

// 身份校验失败前缀（客户端据此连错端口继续探测）
public const IPC_IDENTITY_MISMATCH: String = "IPC_IDENTITY_MISMATCH"

// ============================ 消息 ============================

public class IPCRequest {
    public var id: String = ""
    public var action: String = ""
    // 保序键值负载
    public var data: ArrayList<(String, String)> = ArrayList<(String, String)>()
    public var identity: String = ""

    public init(id!: String = "", action!: String = "",
        data!: ArrayList<(String, String)> = ArrayList<(String, String)>(),
        identity!: String = "") {
        this.id = id
        this.action = action
        this.data = data
        this.identity = identity
    }

    public func dataGet(key: String): ?String {
        for ((k, v) in data) {
            if (k == key) {
                return Some(v)
            }
        }
        return None
    }

    public func toJson(): String {
        let sb = StringBuilder()
        sb.append("{\"id\":\"${auditJsonEscape(id)}\"")
        sb.append(",\"action\":\"${auditJsonEscape(action)}\"")
        sb.append(",\"data\":{")
        var first = true
        for ((k, v) in data) {
            if (!first) {
                sb.append(",")
            }
            first = false
            sb.append("\"${auditJsonEscape(k)}\":\"${auditJsonEscape(v)}\"")
        }
        sb.append("}")
        if (!identity.isEmpty()) {
            sb.append(",\"identity\":\"${auditJsonEscape(identity)}\"")
        }
        sb.append("}")
        return sb.toString()
    }

    public static func fromJson(text: String): ?IPCRequest {
        try {
            let j = JsonValue.fromStr(text).asObject()
            let req = IPCRequest()
            match (j.get("id")) {
                case Some(v) => req.id = v.asString().getValue()
                case None => ()
            }
            match (j.get("action")) {
                case Some(v) => req.action = v.asString().getValue()
                case None => ()
            }
            match (j.get("data")) {
                case Some(d) =>
                    match (d.kind()) {
                        case JsonKind.JsObject =>
                            for ((k, v) in d.asObject().getFields()) {
                                match (v.kind()) {
                                    case JsonKind.JsString => req.data.add((k, v.asString().getValue()))
                                    case _ => req.data.add((k, v.toJsonString()))
                                }
                            }
                        case _ => ()
                    }
                case None => ()
            }
            match (j.get("identity")) {
                case Some(v) => req.identity = v.asString().getValue()
                case None => ()
            }
            return Some(req)
        } catch (_: Exception) {
            return None
        }
    }
}

public class IPCResponse {
    public var id: String = ""
    public var status: String = "" // ok | error
    public var result: String = "" // JSON 序列化结果（简化：字符串）
    public var error: String = ""

    public init(id!: String = "", status!: String = "", result!: String = "",
        error!: String = "") {
        this.id = id
        this.status = status
        this.result = result
        this.error = error
    }

    public static func success(id: String, result!: String = "null"): IPCResponse {
        return IPCResponse(id: id, status: "ok", result: result)
    }

    public static func failure(id: String, message: String): IPCResponse {
        return IPCResponse(id: id, status: "error", error: message)
    }

    public func isOk(): Bool {
        return status == "ok"
    }

    public func toJson(): String {
        let sb = StringBuilder()
        sb.append("{\"id\":\"${auditJsonEscape(id)}\"")
        sb.append(",\"status\":\"${auditJsonEscape(status)}\"")
        let resultJson = if (result.isEmpty()) { "null" } else { result }
        sb.append(",\"result\":${resultJson}")
        sb.append(",\"error\":\"${auditJsonEscape(error)}\"}")
        return sb.toString()
    }

    public static func fromJson(text: String): ?IPCResponse {
        try {
            let j = JsonValue.fromStr(text).asObject()
            let resp = IPCResponse()
            match (j.get("id")) {
                case Some(v) => resp.id = v.asString().getValue()
                case None => ()
            }
            match (j.get("status")) {
                case Some(v) => resp.status = v.asString().getValue()
                case None => ()
            }
            match (j.get("result")) {
                case Some(v) => resp.result = v.toJsonString()
                case None => ()
            }
            match (j.get("error")) {
                case Some(v) => resp.error = v.asString().getValue()
                case None => ()
            }
            return Some(resp)
        } catch (_: Exception) {
            return None
        }
    }
}

// ============================ 端口派生 ============================

const IPC_PORT_BASE: Int64 = 2048
const IPC_PORT_SPAN: Int64 = 49152 - 2048 - 128

// 稳定字符串哈希（h*31；与 Python 实现一致，跨进程确定性）
public func deriveIpcPort(name: String): Int64 {
    var h: Int64 = 0
    for (ch in name.toArray()) {
        h = (h * 31 + Int64(ch)) % 2147483648
    }
    return (h % IPC_PORT_SPAN) + IPC_PORT_BASE
}

// 消息 id 生成（时间戳 + 计数器 → hex，对齐 uuid 用途）
class IpcIdCounter {
    public var v: Int64 = 0
}
let IPC_ID_COUNTER = IpcIdCounter()
let IPC_ID_LOCK = ReentrantMutex()

public func newIpcMessageId(): String {
    synchronized (IPC_ID_LOCK) {
        IPC_ID_COUNTER.v += 1
        let ms = nowMsExt()
        return "ipc-${hex8(UInt64(ms))}-${hex8(UInt64(IPC_ID_COUNTER.v))}"
    }
}

// ============================ socket 行读写 ============================

// 从 socket 读一行（\n 分隔；缓冲区跨调用复用保留预读数据）
class LineBuffer {
    var buf = ArrayList<Byte>()

    func feed(chunk: Array<Byte>, n: Int64): Unit {
        for (i in 0..n) {
            buf.add(chunk[i])
        }
    }

    // 缓冲中有完整行时返回该行（不含换行符）
    func takeLine(): ?String {
        var nl = -1
        for (i in 0..buf.size) {
            if (buf[i] == 0x0A) {
                nl = Int64(i)
                break
            }
        }
        if (nl < 0) {
            return None
        }
        let arr = Array<Byte>(nl, { i => buf[i] })
        // 剥 \r
        var len = nl
        if (len > 0 && arr[len - 1] == 0x0D) {
            len -= 1
        }
        let line = String.fromUtf8(arr[0..len])
        buf.remove(0..(nl + 1))
        return Some(line)
    }
}

func sockReadLine(sock: TcpSocket, lb: LineBuffer): ?String {
    while (true) {
        match (lb.takeLine()) {
            case Some(l) => return Some(l)
            case None => ()
        }
        let chunk = Array<Byte>(4096, { _ => 0u8 })
        let n = sock.read(chunk)
        if (n <= 0) {
            // 连接关闭：缓冲剩余数据作为最后一行
            if (lb.buf.size == 0) {
                return None
            }
            let arr = Array<Byte>(lb.buf.size, { i => lb.buf[i] })
            lb.buf = ArrayList<Byte>()
            return Some(String.fromUtf8(arr))
        }
        lb.feed(chunk, n)
    }
    return None
}

func sockWriteLine(sock: TcpSocket, text: String): Unit {
    sock.write((text + "\n").toArray())
}

// ============================ 服务端 ============================

// 请求处理器：(action, data) → 结果字符串（JSON）；抛异常 → error 响应
public type IpcHandler = (String, ArrayList<(String, String)>) -> String

public class IPCServer {
    let pipeName: String
    public let port: Int64
    private var handlerOpt: ?IpcHandler = None
    private let running = AtomicBool(false)
    private let identityLock = ReentrantMutex()
    public var boundPort: Int64 = 0

    public init(pipeName: String) {
        this.pipeName = pipeName
        this.port = deriveIpcPort(pipeName)
    }

    public func onRequest(h: IpcHandler): Unit {
        handlerOpt = Some(h)
    }

    // 启动（后台线程 accept 循环）。端口被占时依次 +1 重试（最多 8 次）。
    public func start(): Unit {
        running.store(true)
        let server = this
        spawn {
            server.acceptLoop()
        }
    }

    func acceptLoop(): Unit {
        var attempt = 0
        var server: ?TcpServerSocket = None
        while (attempt < 8 && server.isNone()) {
            let port = this.port + attempt
            try {
                let addr = IPSocketAddress.parse("127.0.0.1:${port}")
                let s = TcpServerSocket(bindAt: addr)
                s.bind()
                server = Some(s)
                synchronized (identityLock) {
                    boundPort = port
                }
            } catch (_: Exception) {
                attempt += 1
            }
        }
        match (server) {
            case None => return
            case Some(s) =>
                while (running.load()) {
                    try {
                        let sock = s.accept()
                        let sv = this
                        spawn {
                            sv.serveConn(sock)
                        }
                    } catch (_: Exception) {
                        return
                    }
                }
                try {
                    s.close()
                } catch (_: Exception) {}
        }
    }

    func serveConn(sock: TcpSocket): Unit {
        let lb = LineBuffer()
        try {
            while (running.load()) {
                match (sockReadLine(sock, lb)) {
                    case None => break
                    case Some(line) =>
                        if (line.isEmpty()) {
                            continue
                        }
                        match (IPCRequest.fromJson(line)) {
                            case None =>
                                sockWriteLine(sock, IPCResponse.failure("", "invalid request json").toJson())
                            case Some(req) =>
                                // identity 校验（空 identity 向后兼容）
                                if (!req.identity.isEmpty() && req.identity != pipeName) {
                                    sockWriteLine(sock, IPCResponse.failure(req.id,
                                        IPC_IDENTITY_MISMATCH).toJson())
                                    continue
                                }
                                let resp = dispatch(req)
                                sockWriteLine(sock, resp.toJson())
                        }
                }
            }
        } catch (_: Exception) {}
        try {
            sock.close()
        } catch (_: Exception) {}
    }

    func dispatch(req: IPCRequest): IPCResponse {
        match (handlerOpt) {
            case None => return IPCResponse.failure(req.id, "no handler registered")
            case Some(h) =>
                try {
                    let result = h(req.action, req.data)
                    return IPCResponse.success(req.id, result: result)
                } catch (e: Exception) {
                    return IPCResponse.failure(req.id, e.message)
                }
        }
    }

    public func stop(): Unit {
        running.store(false)
    }
}

// ============================ 客户端 ============================

public class IPCClient {
    let pipeName: String
    public let port: Int64
    private var sockOpt: ?TcpSocket = None

    public init(pipeName: String) {
        this.pipeName = pipeName
        this.port = deriveIpcPort(pipeName)
    }

    // 连接（惰性；端口依次 +1 探测至多 8 个候选）
    func connect(): TcpSocket {
        match (sockOpt) {
            case Some(s) => return s
            case None => ()
        }
        var attempt = 0
        while (attempt < 8) {
            let port = this.port + attempt
            try {
                let s = TcpSocket("127.0.0.1", UInt16(port))
                s.connect(timeout: None)
                sockOpt = Some(s)
                return s
            } catch (_: Exception) {
                attempt += 1
            }
        }
        throw IPCError("IPC 连接失败: ${pipeName}（探测端口 ${port}..${port + 7}）")
    }

    // 发送请求并等待同 id 响应
    public func send(req: IPCRequest): IPCResponse {
        let sock = connect()
        sockWriteLine(sock, req.toJson())
        let lb = LineBuffer()
        while (true) {
            match (sockReadLine(sock, lb)) {
                case None => throw IPCError("IPC 连接关闭且无响应")
                case Some(line) =>
                    match (IPCResponse.fromJson(line)) {
                        case None => throw IPCError("IPC 响应格式错误: ${line}")
                        case Some(resp) =>
                            if (resp.id == req.id || resp.id.isEmpty()) {
                                return resp
                            }
                            // id 不匹配：继续读（陈旧响应丢弃）
                    }
            }
        }
        return IPCResponse.failure(req.id, "unreachable")
    }

    // 便捷调用
    public func call(action: String, data!: ArrayList<(String, String)> = ArrayList<(String, String)>()): IPCResponse {
        let req = IPCRequest(id: newIpcMessageId(), action: action, data: data,
            identity: pipeName)
        return send(req)
    }

    public func close(): Unit {
        match (sockOpt) {
            case Some(s) =>
                try {
                    s.close()
                } catch (_: Exception) {}
                sockOpt = None
            case None => ()
        }
    }
}
