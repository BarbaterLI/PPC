package ppc_text

/*
 * LLM 辅助域（M3 / T3.3）：OpenAI 兼容客户端、引号级标注、发声人分配、候选召回。
 *
 * 对齐 Python: src/text/ai_annotate.py、llm_assign.py、cast_discover.py。
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.collection.HashSet
import std.env
import std.io.InputStream
import std.fs.Directory
import std.fs.File
import std.fs.rename
import stdx.crypto.digest.SHA256
import stdx.encoding.json.JsonValue
import stdx.encoding.json.JsonObject
import stdx.encoding.json.JsonKind
import stdx.net.http.Client
import stdx.net.http.ClientBuilder
import stdx.net.http.HttpRequestBuilder

// ================================ JSON 工具 ================================

// JSON 字符串转义
func jsonEscape(s: String): String {
    var sb = StringBuilder()
    for (r in s.toRuneArray()) {
        if (r == r'"') {
            sb.append("\\\"")
        } else if (r == r'\\') {
            sb.append("\\\\")
        } else if (r == r'\n') {
            sb.append("\\n")
        } else if (r == r'\r') {
            sb.append("\\r")
        } else if (r == r'\t') {
            sb.append("\\t")
        } else if (UInt32(r) < 0x20u32) {
            sb.append("\\u")
            let c = UInt32(r)
            sb.append(hexDigit(Int64((c >> 12) & 0xFu32)))
            sb.append(hexDigit(Int64((c >> 8) & 0xFu32)))
            sb.append(hexDigit(Int64((c >> 4) & 0xFu32)))
            sb.append(hexDigit(Int64(c & 0xFu32)))
        } else {
            sb.append(r)
        }
    }
    sb.toString()
}

func hexDigit(v: Int64): String {
    let table = "0123456789abcdef"
    let rs = table.toRuneArray()
    if (v >= 0 && v < rs.size) {
        return runeToStringText(rs[v])
    }
    "0"
}

// 从模型输出里提取第一个 JSON 对象（容忍代码块/前后缀说明）
public func extractJsonObject(text: String): Option<JsonObj> {
    if (text.size == 0) {
        return None
    }
    let candidates = ArrayList<String>()
    let rs = text.toRuneArray()
    let n = rs.size
    // 代码块 ```json ... ```（全部以 rune 索引操作，避免字节切片错位）
    match (findFrom(text, "```", 0)) {
        case Some(fenceStart) =>
            match (findFrom(text, "```", fenceStart + 3)) {
                case Some(fenceEnd) =>
                    var body = runesToStringText(rs.toArray()[(fenceStart + 3)..fenceEnd])
                    // 去掉 json 语言标注
                    if (body.startsWith("json")) {
                        body = body[4..body.size]
                    }
                    candidates.add(trimSpaces(body))
                case None => ()
            }
        case None => ()
    }
    candidates.add(trimSpaces(text))
    // 第一个 { 到最后一个 }（rune 索引）
    var st = -1
    var en = -1
    for (i in 0..n) {
        if (rs[i] == r'{' && st < 0) {
            st = i
        }
        if (rs[i] == r'}') {
            en = i
        }
    }
    if (st >= 0 && en > st) {
        candidates.add(runesToStringText(rs.toArray()[st..(en + 1)]))
    }
    for (raw in candidates) {
        try {
            let v = JsonValue.fromStr(raw)
            match (v.kind()) {
                case JsonKind.JsObject => return Some(JsonObj(v.asObject()))
                case _ => continue
            }
        } catch (_: Exception) {
            continue
        }
    }
    None
}

// JsonObject 的薄封装（安全取值）
public class JsonObj {
    private let obj: JsonObject

    init(obj: JsonObject) {
        this.obj = obj
    }

    public func has(key: String): Bool {
        try {
            let _ = this.obj[key]
            true
        } catch (_: Exception) {
            false
        }
    }

    public func getStr(key: String): Option<String> {
        match (this.obj.get(key)) {
            case Some(v) =>
                match (v.kind()) {
                    case JsonKind.JsString => return Some(v.asString().getValue())
                    case _ => return None
                }
            case None => return None
        }
    }

    public func getInt(key: String): Option<Int64> {
        match (this.obj.get(key)) {
            case Some(v) =>
                match (v.kind()) {
                    case JsonKind.JsInt => return Some(v.asInt().getValue())
                    case JsonKind.JsFloat => return Some(Int64(v.asFloat().getValue()))
                    case _ => return None
                }
            case None => return None
        }
    }

    public func getArr(key: String): Option<ArrayList<JsonValue>> {
        match (this.obj.get(key)) {
            case Some(v) =>
                match (v.kind()) {
                    case JsonKind.JsArray =>
                        let out = ArrayList<JsonValue>()
                        let arr = v.asArray()
                        for (i in 0..arr.size()) {
                            match (arr.get(i)) {
                                case Some(item) => out.add(item)
                                case None => ()
                            }
                        }
                        return Some(out)
                    case _ => return None
                }
            case None => return None
        }
    }

    public func getObj(key: String): Option<JsonObj> {
        match (this.obj.get(key)) {
            case Some(v) =>
                match (v.kind()) {
                    case JsonKind.JsObject => return Some(JsonObj(v.asObject()))
                    case _ => return None
                }
            case None => return None
        }
    }

    public func raw(): JsonObject {
        this.obj
    }
}

// ================================ OpenAI 兼容客户端 ================================

public struct LlmConfig {
    public var apiKey: String = ""
    public var baseUrl: String = "" // 如 https://api.openai.com/v1（留空用官方）
    public var model: String = ""
    public var temperature: Float64 = 0.0
    public var maxOutputTokens: Int64 = 16384
    public var timeoutSecs: Int64 = 900

    public init() {}
}

public class OpenAiCompatClient {
    private let cfg: LlmConfig
    private let client: Client

    public init(cfg: LlmConfig) {
        this.cfg = cfg
        this.client = ClientBuilder()
            .readTimeout(Duration.second * (if (cfg.timeoutSecs < 1) { 1 } else { cfg.timeoutSecs }))
            .writeTimeout(Duration.second * 60)
            .build()
    }

    // 解析 API Key：配置 → PPC_LLM_API_KEY → OPENAI_API_KEY
    public static func resolveApiKey(cfg: LlmConfig): String {
        var key = trimSpaces(cfg.apiKey)
        if (key.size == 0) {
            key = trimSpaces(env.getVariable("PPC_LLM_API_KEY") ?? "")
        }
        if (key.size == 0) {
            key = trimSpaces(env.getVariable("OPENAI_API_KEY") ?? "")
        }
        key
    }

    // chat/completions：返回首个 choice 的 content
    public func chat(system: String, user: String): String {
        let key = OpenAiCompatClient.resolveApiKey(this.cfg)
        if (key.size == 0) {
            throw IllegalArgumentException("缺少 LLM API Key（tts.annotate.api_key 或 PPC_LLM_API_KEY）")
        }
        let base = if (this.cfg.baseUrl.size > 0) { this.cfg.baseUrl } else { "https://api.openai.com/v1" }
        let url = if (base.endsWith("/")) { base + "chat/completions" } else { base + "/chat/completions" }
        // 请求体
        var body = StringBuilder()
        body.append("{\"model\":\"")
        body.append(jsonEscape(this.cfg.model))
        body.append("\",\"temperature\":")
        body.append(this.cfg.temperature.toString())
        body.append(",\"max_tokens\":")
        body.append(this.cfg.maxOutputTokens.toString())
        body.append(",\"messages\":[{\"role\":\"system\",\"content\":\"")
        body.append(jsonEscape(system))
        body.append("\"},{\"role\":\"user\",\"content\":\"")
        body.append(jsonEscape(user))
        body.append("\"}]}")
        let req = HttpRequestBuilder()
            .post()
            .url(url)
            .header("Authorization", "Bearer ${key}")
            .header("Content-Type", "application/json")
            .header("Accept", "application/json")
            .body(body.toString())
            .build()
        let resp = this.client.send(req)
        if (resp.status != 200u16) {
            throw IllegalArgumentException("LLM 请求失败：HTTP ${resp.status.toString()}")
        }
        let bytes = readAllBytes(resp.body)
        let text = String.fromUtf8(bytes.toArray())
        let parsed = JsonValue.fromStr(text)
        match (parsed.kind()) {
            case JsonKind.JsObject => ()
            case _ => throw IllegalArgumentException("LLM 返回非对象")
        }
        let root = JsonObj(parsed.asObject())
        match (root.getArr("choices")) {
            case Some(choices) =>
                if (choices.size == 0) {
                    throw IllegalArgumentException("LLM 返回空 choices")
                }
                let choice = choices[0]
                match (choice.kind()) {
                    case JsonKind.JsObject => ()
                    case _ => throw IllegalArgumentException("LLM choice 非对象")
                }
                let msg = JsonObj(choice.asObject()).getObj("message")
                match (msg) {
                    case Some(m) =>
                        match (m.getStr("content")) {
                            case Some(c) =>
                                let t = trimSpaces(c)
                                if (t.size == 0) {
                                    throw IllegalArgumentException("LLM 返回空内容（可能是 max_output_tokens 过小）")
                                }
                                return t
                            case None => throw IllegalArgumentException("LLM 返回无 content")
                        }
                    case None => throw IllegalArgumentException("LLM 返回无 message")
                }
            case None => throw IllegalArgumentException("LLM 返回空 choices")
        }
    }
}

// ================================ 引号级标注 ================================

public class AnnotationError <: Exception {
    init(msg: String) {
        super(msg)
    }
}

public struct AnnotationResult {
    public let speakers: ArrayList<String>
    public let model: String
    public let runs: Int64
    public let cached: Bool

    public init(speakers: ArrayList<String>, model: String, runs: Int64, cached: Bool) {
        this.speakers = speakers
        this.model = model
        this.runs = runs
        this.cached = cached
    }
}

// 角色表指纹（规范名 + 别名，顺序无关）
public func rolesSignature(roles: HashMap<String, ArrayList<String>>): String {
    let parts = ArrayList<String>()
    let names = ArrayList<String>()
    for ((n, _) in roles) {
        names.add(n)
    }
    sortStrings(names)
    for (n in names) {
        var aliasList = ArrayList<String>()
        match (roles.get(n)) {
            case Some(l) =>
                for (a in l) {
                    aliasList.add(a)
                }
            case None => ()
        }
        sortStrings(aliasList)
        var joined = StringBuilder()
        for (i in 0..aliasList.size) {
            if (i > 0) {
                joined.append(",")
            }
            joined.append(aliasList[i])
        }
        parts.add("${n}:${joined.toString()}")
    }
    var joinedParts = StringBuilder()
    for (i in 0..parts.size) {
        if (i > 0) {
            joinedParts.append("\u{0}")
        }
        joinedParts.append(parts[i])
    }
    let sha = SHA256()
    sha.write(joinedParts.toString().toArray())
    toHex16(sha.finish())
}

func toHex16(digest: Array<Byte>): String {
    var sb = StringBuilder()
    for (i in 0..8) {
        let b = UInt32(digest[i])
        sb.append(hexDigit(Int64((b >> 4) & 0xFu32)))
        sb.append(hexDigit(Int64(b & 0xFu32)))
    }
    sb.toString()
}

func sortStrings(l: ArrayList<String>): Unit {
    var i = 1
    while (i < l.size) {
        var j = i
        while (j > 0 && l[j - 1] > l[j]) {
            let t = l[j - 1]
            l[j - 1] = l[j]
            l[j] = t
            j -= 1
        }
        i += 1
    }
}

// 章节级标注缓存：<目录>/<指纹>.[<角色表指纹>].json
public class AnnotationCache {
    public let directory: String

    public init(directory: String) {
        this.directory = directory
    }

    public func pathFor(text: String, rolesSig!: Option<String> = None): String {
        let stem = textFingerprint(text)
        match (rolesSig) {
            case Some(sig) => "${this.directory}/${stem}.${sig}.json"
            case None => "${this.directory}/${stem}.json"
        }
    }

    public func get(text: String, rolesSig!: Option<String> = None): Option<ArrayList<String>> {
        // 候选：指定指纹 → 任意指纹 → 旧命名
        let stem = textFingerprint(text)
        let candidates = ArrayList<String>()
        match (rolesSig) {
            case Some(sig) => candidates.add("${this.directory}/${stem}.${sig}.json")
            case None =>
                try {
                    for (info in Directory.readFrom(this.directory)) {
                        let name = info.path.toString()
                        if (name.contains("${stem}.") && name.endsWith(".json")) {
                            candidates.add(name)
                        }
                    }
                } catch (_: Exception) {
                    ()
                }
        }
        let legacy = "${this.directory}/${stem}.json"
        if (!candidates.contains(legacy)) {
            candidates.add(legacy)
        }
        let expected = quoteSpans(text).size
        for (p in candidates) {
            match (readCacheFile(p, rolesSig, expected)) {
                case Some(speakers) => return Some(speakers)
                case None => continue
            }
        }
        None
    }

    private func readCacheFile(path: String, rolesSig: Option<String>, expected: Int64): Option<ArrayList<String>> {
        let content = try {
            readTextFileUtf8(path)
        } catch (_: Exception) {
            return None
        }
        let parsed = try {
            JsonValue.fromStr(content)
        } catch (_: Exception) {
            return None
        }
        match (parsed.kind()) {
            case JsonKind.JsObject => ()
            case _ => return None
        }
        let root = JsonObj(parsed.asObject())
        // 角色表校验
        match (rolesSig) {
            case Some(sig) =>
                match (root.getStr("roles")) {
                    case Some(stored) =>
                        if (stored != sig) {
                            return None // 角色表已变 → 作废
                        }
                    case None => () // 旧格式：保守接受
                }
            case None => ()
        }
        match (root.getArr("speakers")) {
            case Some(arr) =>
                if (Int64(arr.size) != expected) {
                    return None
                }
                let out = ArrayList<String>()
                for (v in arr) {
                    match (v.kind()) {
                        case JsonKind.JsString => out.add(v.asString().getValue())
                        case _ => out.add("?")
                    }
                }
                return Some(out)
            case None => return None
        }
    }

    public func put(text: String, speakers: ArrayList<String>, model: String,
        rolesSig!: Option<String> = None): String {
        try {
            Directory.create(this.directory, recursive: true)
        } catch (_: Exception) {
            ()
        }
        let path = this.pathFor(text, rolesSig: rolesSig)
        var sb = StringBuilder()
        sb.append("{\"model\":\"")
        sb.append(jsonEscape(model))
        sb.append("\",\"roles\":")
        match (rolesSig) {
            case Some(sig) => sb.append("\"${sig}\"")
            case None => sb.append("null")
        }
        sb.append(",\"quotes\":${speakers.size},\"speakers\":[")
        for (i in 0..speakers.size) {
            if (i > 0) {
                sb.append(",")
            }
            sb.append("\"")
            sb.append(jsonEscape(speakers[i]))
            sb.append("\"")
        }
        sb.append("]}")
        atomicWriteText(path, sb.toString())
        path
    }
}

func readTextFileUtf8(path: String): String {
    let bytes = File.readFrom(path)
    // 去 BOM
    var start = 0
    if (bytes.size >= 3 && bytes[0] == 0xEFu8 && bytes[1] == 0xBBu8 && bytes[2] == 0xBFu8) {
        start = 3
    }
    String.fromUtf8(bytes.toArray()[start..bytes.size])
}

func atomicWriteText(path: String, content: String): Unit {
    let tmp = path + ".tmp"
    File.writeTo(tmp, content.toArray())
    rename(tmp, to: path, overwrite: true)
}

// 标注系统提示词（对齐 Python _SYSTEM，语义逐条一致）
let ANNOTATE_SYSTEM = "你是中文有声书的配音标注器。你的唯一任务是判定引号片段由哪个角色说出。\n" +
    "输入包含三部分：\n" +
    "- 角色表：可用的说话人名单（括号内是该角色的别名）\n" +
    "- 前文（可选）：仅供理解上下文，不需要标注\n" +
    "- 待标注正文：每个引号片段前插入了 ⟦i⟧ 序号，从 0 连续编号\n" +
    "判定依据，按可信度从高到低：\n" +
    "1. 引号前后的归属句（\"李明说道：\"、\"……\"李明说）\n" +
    "2. 附近 1-3 句内的动作/神态描写（\"李明皱眉：\"\"三鬼围了过来：\"）\n" +
    "3. 对话轮次的交替规律（连续引号通常换人）\n" +
    "4. 上下文语境（谁在场、谁在回应什么）\n" +
    "硬性规则：\n" +
    "1. 说话人只能是：角色表中的规范名 / \"其他:名称\"（表外次要人物）/ \"?\"\n" +
    "2. 【禁止合并角色】角色表里每一项都是独立的人。即使你怀疑两个名字是同一人，也绝不能把 A 的台词判给 B。\n" +
    "3. 引号内引述第三方的话仍属于当前说话人，不得改判。\n" +
    "4. 书信、短信、标语、屏幕文字等无人称内容记为 \"旁白\"。\n" +
    "5. 不确定一律写 \"?\"，禁止猜测——错一个人比认不出来代价更高。\n" +
    "输出要求：\n" +
    "- 只输出一个 JSON 对象，能被 json.loads 直接解析，不要 Markdown 代码块或解释。\n" +
    "- 用游程表示连续同说话人的区间：{\"runs\": [[起, 止, \"说话人\"], ...], \"suspects\": []}\n" +
    "- 所有游程必须无缝覆盖 0 到 N-1：不重叠、不遗漏、不留空洞。\n" +
    "- suspects 可为空数组，每项 {\"a\": \"名字1\", \"b\": \"名字2\", \"evidence\": \"原文一句\"}。"

// 在每个引号区间起点插入 ⟦i⟧
func numberedText(text: String): (String, Int64) {
    let spans = quoteSpans(text)
    let rs = text.toRuneArray()
    var out = StringBuilder()
    var prev = 0
    for (i in 0..spans.size) {
        let (start, _) = spans[i]
        out.append(runesToStringText(rs.toArray()[prev..start]))
        out.append("⟦${i}⟧")
        prev = start
    }
    out.append(runesToStringText(rs.toArray()[prev..rs.size]))
    (out.toString(), Int64(spans.size))
}

func roleTableText(roles: HashMap<String, ArrayList<String>>): String {
    let parts = ArrayList<String>()
    let names = ArrayList<String>()
    for ((n, _) in roles) {
        names.add(n)
    }
    sortStrings(names)
    for (n in names) {
        match (roles.get(n)) {
            case Some(aliases) =>
                if (aliases.size > 0) {
                    var joined = StringBuilder()
                    for (i in 0..aliases.size) {
                        if (i > 0) {
                            joined.append("、")
                        }
                        joined.append(aliases[i])
                    }
                    parts.add("${n}（又名：${joined.toString()}）")
                } else {
                    parts.add(n)
                }
            case None => parts.add(n)
        }
    }
    stringJoinText(parts, "、")
}

// 游程展开为逐引号说话人（无缝覆盖校验）
func expandRuns(runs: ArrayList<JsonValue>, n: Int64): (Option<ArrayList<String>>, String) {
    let arr = ArrayList<Option<String>>(n, { _: Int64 => None })
    for (item in runs) {
        match (item.kind()) {
            case JsonKind.JsArray => ()
            case _ => return (None, "坏游程（非数组）")
        }
        let run = ArrayList<JsonValue>()
        let rawArr = item.asArray()
        for (i in 0..rawArr.size()) {
            match (rawArr.get(i)) {
                case Some(v) => run.add(v)
                case None => ()
            }
        }
        if (run.size != 3) {
            return (None, "坏游程（长度非 3）")
        }
        var lo = 0
        match (run[0].kind()) {
            case JsonKind.JsInt => lo = run[0].asInt().getValue()
            // 浮点下标是模型常见笔误，必须拒掉
            case JsonKind.JsFloat => return (None, "游程下标不是整数")
            case _ => return (None, "游程下标非数字")
        }
        var hi = 0
        match (run[1].kind()) {
            case JsonKind.JsInt => hi = run[1].asInt().getValue()
            case JsonKind.JsFloat => return (None, "游程下标不是整数")
            case _ => return (None, "游程下标非数字")
        }
        var name = ""
        match (run[2].kind()) {
            case JsonKind.JsString => name = trimSpaces(run[2].asString().getValue())
            case _ => ()
        }
        if (lo < 0 || hi >= n || hi < lo) {
            return (None, "游程越界 [${lo}, ${hi}]")
        }
        var k = lo
        while (k <= hi) {
            if (arr[k].isSome()) {
                return (None, "游程重叠 @${k}")
            }
            arr[k] = Some(if (name.size == 0) { "?" } else { name })
            k += 1
        }
    }
    let out = ArrayList<String>()
    for (i in 0..n) {
        match (arr[i]) {
            case Some(v) => out.add(v)
            case None => return (None, "覆盖不全，缺 @${i}")
        }
    }
    (Some(out), "")
}

// AI 标注器
public class AIAnnotator {
    private let cfg: LlmConfig
    private let client: OpenAiCompatClient

    public init(cfg: LlmConfig) {
        this.cfg = cfg
        this.client = OpenAiCompatClient(cfg)
    }

    public func annotate(text: String, roles: HashMap<String, ArrayList<String>>,
        cache!: Option<AnnotationCache> = None): AnnotationResult {
        let (_, n) = numberedText(text)
        if (n == 0) {
            return AnnotationResult(ArrayList<String>(), "", 0, false)
        }
        // 缓存命中
        let sig = rolesSignature(roles)
        match (cache) {
            case Some(c) =>
                match (c.get(text, rolesSig: Some(sig))) {
                    case Some(speakers) => return AnnotationResult(speakers, this.cfg.model, 0, true)
                    case None => ()
                }
            case None => ()
        }
        let (numbered, _) = numberedText(text)
        let baseUser = "【角色表】${roleTableText(roles)}\n\n【待标注正文】共 ${n} 个引号，序号 0..${n - 1}\n\n" +
            "### 前文（仅供参考，不需要标注）\n（无）\n\n### 待标注正文\n${numbered}"
        var reason = ""
        var attempt = 0
        while (attempt < 2) {
            let user = if (attempt == 0) {
                baseUser
            } else {
                baseUser + "\n\n上一次输出不合格：${reason}。请严格输出 JSON，并确保 runs 无缝覆盖 0..${n - 1}（不重叠、不遗漏）。"
            }
            let raw = this.client.chat(ANNOTATE_SYSTEM, user)
            let data = extractJsonObject(raw)
            match (data) {
                case None =>
                    reason = "输出中没有 JSON 对象"
                    attempt += 1
                    continue
                case Some(obj) =>
                    match (obj.getArr("runs")) {
                        case None =>
                            reason = "runs 不是数组"
                            attempt += 1
                            continue
                        case Some(runs) =>
                            let (speakers, problem) = expandRuns(runs, n)
                            match (speakers) {
                                case None =>
                                    reason = problem
                                    attempt += 1
                                    continue
                                case Some(list) =>
                                    match (cache) {
                                        case Some(c) => c.put(text, list, this.cfg.model, rolesSig: Some(sig))
                                        case None => ()
                                    }
                                    return AnnotationResult(list, this.cfg.model, Int64(runs.size), false)
                            }
                    }
            }
        }
        throw AnnotationError("标注两次仍不合格: ${reason}")
    }
}

// ================================ 发声人分配 ================================

public class LlmSpeakerAssignError <: Exception {
    init(msg: String) {
        super(msg)
    }
}

let ASSIGN_SYSTEM = "你是一名中文有声书配音导演。你的任务是为小说正文分配配音音色。\n" +
    "严格遵守以下规则：\n" +
    "1. 只能从「候选音色」列表中选择音色，不得编造任何其它音色名。\n" +
    "2. 只能登记在正文中真实出现过的角色名（人名）；不要臆造角色。\n" +
    "3. 旁白使用 narrator 音色；未登记角色一律回流到旁白。\n" +
    "4. 输出必须是**单个 JSON 对象**，不要包含任何解释、注释或 Markdown 代码块。\n" +
    "输出格式（严格）：\n" +
    "{\n  \"narrator\": \"<候选音色之一>\",\n  \"roles\": {\"角色名\": \"<候选音色之一>\"}\n}"

// 按段落边界切块（不超过 chunkChars）
public func splitChunks(text: String, chunkChars: Int64): ArrayList<String> {
    let cc = if (chunkChars < 200) { 200 } else { chunkChars }
    let rs = text.toRuneArray()
    if (rs.size <= cc) {
        let out = ArrayList<String>()
        if (trimSpaces(text).size > 0) {
            out.add(text)
        }
        return out
    }
    let chunks = ArrayList<String>()
    var buf = StringBuilder()
    var size = 0
    for (line in splitLinesKeepEnds(text)) {
        let lineRunes = line.toRuneArray()
        if (size + lineRunes.size > cc && buf.size > 0) {
            chunks.add(buf.toString())
            buf = StringBuilder()
            size = 0
        }
        var para = line
        var paraRunes = para.toRuneArray()
        while (paraRunes.size > cc) {
            chunks.add(runesToStringText(paraRunes.toArray()[0..cc]))
            para = runesToStringText(paraRunes.toArray()[cc..paraRunes.size])
            paraRunes = para.toRuneArray()
        }
        buf.append(para)
        size += paraRunes.size
    }
    if (buf.size > 0) {
        chunks.add(buf.toString())
    }
    let out = ArrayList<String>()
    for (c in chunks) {
        if (trimSpaces(c).size > 0) {
            out.add(c)
        }
    }
    out
}

func splitLinesKeepEnds(text: String): ArrayList<String> {
    let out = ArrayList<String>()
    var cur = StringBuilder()
    let rs = text.toRuneArray()
    var i = 0
    while (i < rs.size) {
        if (rs[i] == r'\r') {
            cur.append('\r')
            if (i + 1 < rs.size && rs[i + 1] == r'\n') {
                cur.append('\n')
                i += 1
            }
            out.add(cur.toString())
            cur = StringBuilder()
        } else if (rs[i] == r'\n') {
            cur.append('\n')
            out.add(cur.toString())
            cur = StringBuilder()
        } else {
            cur.append(rs[i])
        }
        i += 1
    }
    if (cur.size > 0) {
        out.add(cur.toString())
    }
    out
}

// LLM 发声人分配器
public class LlmSpeakerAssigner {
    private let cfg: LlmConfig
    private let client: OpenAiCompatClient
    public let candidateVoices: ArrayList<String>
    public let mainRoles: HashMap<String, String>
    public let chunkChars: Int64
    public let narrator: String
    public let defaultVoice: String

    public init(cfg: LlmConfig, candidateVoices!:ArrayList<String> = ArrayList<String>(),
        mainRoles!: HashMap<String, String> = HashMap<String, String>(),
        chunkChars!: Int64 = 6000, narrator!: String = "",
        defaultVoice!: String = "") {
        this.cfg = cfg
        this.client = OpenAiCompatClient(cfg)
        this.candidateVoices = candidateVoices
        this.mainRoles = mainRoles
        this.chunkChars = chunkChars
        this.narrator = narrator
        this.defaultVoice = defaultVoice
    }

    // 对单个文本块询问角色表
    func askChunk(chunk: String, voices: ArrayList<String>,
        pinned: HashMap<String, String>): Option<JsonObj> {
        let pinnedParts = ArrayList<String>()
        let keys = ArrayList<String>()
        for ((k, _) in pinned) {
            keys.add(k)
        }
        sortStrings(keys)
        for (k in keys) {
            pinnedParts.add("${k}→${pinned.get(k).getOrThrow()}")
        }
        let pinnedTxt = if (pinnedParts.size > 0) { stringJoinText(pinnedParts, "、") } else { "（无）" }
        let user = "候选音色：${stringJoinText(voices, ", ")}\n已固定的主要角色（必须原样保留，不得改写）：${pinnedTxt}\n\n正文：\n${chunk}"
        let content = this.client.chat(ASSIGN_SYSTEM, user)
        extractJsonObject(content)
    }

    // 为 text 产出 Cast；失败抛 LlmSpeakerAssignError
    public func assign(text: String, baseCast!: Option<Cast> = None): Cast {
        var voices = ArrayList<String>()
        for (v in this.candidateVoices) {
            if (v.size > 0) {
                voices.add(v)
            }
        }
        if (voices.size == 0) {
            match (baseCast) {
                case Some(bc) =>
                    let pool = HashSet<String>()
                    for ((_, v) in bc.roles) {
                        pool.add(v)
                    }
                    for ((_, v) in this.mainRoles) {
                        pool.add(v)
                    }
                    match (bc.narrator) {
                        case Some(v) => pool.add(v)
                        case None => ()
                    }
                    match (bc.defaultVoice) {
                        case Some(v) => pool.add(v)
                        case None => ()
                    }
                    let sorted = ArrayList<String>()
                    for (v in pool) {
                        sorted.add(v)
                    }
                    sortStrings(sorted)
                    voices = sorted
                case None => ()
            }
        }
        if (voices.size == 0) {
            throw LlmSpeakerAssignError("候选音色池为空：请配置 tts.llm_assign.candidate_voices（或提供含音色的 cast）")
        }
        var cc = if (this.chunkChars > 0) { this.chunkChars } else { 6000 }
        let chunks = splitChunks(text, cc)
        if (chunks.size == 0) {
            throw LlmSpeakerAssignError("待分配文本为空")
        }
        // 投票
        let roleVotes = HashMap<String, HashMap<String, Int64>>()
        let narratorVotes = HashMap<String, Int64>()
        let allowed = HashSet<String>()
        for (v in voices) {
            allowed.add(v)
        }
        var answered = 0
        for (chunk in chunks) {
            var data: Option<JsonObj> = None
            try {
                data = this.askChunk(chunk, voices, this.mainRoles)
            } catch (_: Exception) {
                data = None
            }
            match (data) {
                case None => continue
                case Some(obj) => ()
            }
            answered += 1
            let obj = this.askChunkCache(chunk, voices, this.mainRoles)
            match (obj) {
                case None => continue
                case Some(o) =>
                    match (o.getStr("narrator")) {
                        case Some(n) =>
                            if (allowed.contains(n)) {
                                match (narratorVotes.get(n)) {
                                    case Some(c) => narratorVotes.add(n, c + 1)
                                    case None => narratorVotes.add(n, 1)
                                }
                            }
                        case None => ()
                    }
                    match (o.getObj("roles")) {
                        case Some(rolesObj) =>
                            let raw = rolesObj.raw()
                            for ((role, voiceVal) in raw.getFields()) {
                                let roleName = trimSpaces(role)
                                if (roleName.size == 0 || roleName.toRuneArray().size > 12) {
                                    continue
                                }
                                match (voiceVal.kind()) {
                                    case JsonKind.JsString => ()
                                    case _ => continue
                                }
                                let voiceName = trimSpaces(voiceVal.asString().getValue())
                                if (!allowed.contains(voiceName)) {
                                    continue
                                }
                                if (!chunk.contains(roleName)) {
                                    continue
                                }
                                match (roleVotes.get(roleName)) {
                                    case Some(m) =>
                                        match (m.get(voiceName)) {
                                            case Some(c) => m.add(voiceName, c + 1)
                                            case None => m.add(voiceName, 1)
                                        }
                                    case None =>
                                        let m = HashMap<String, Int64>()
                                        m.add(voiceName, 1)
                                        roleVotes.add(roleName, m)
                                }
                            }
                        case None => ()
                    }
            }
        }
        if (answered == 0) {
            throw LlmSpeakerAssignError("所有分块的 LLM 分配都失败（网络/额度/输出格式）")
        }
        // 汇总
        let rolesOut = HashMap<String, String>()
        for ((role, votes) in roleVotes) {
            var best = ""
            var bestCount = -1
            for ((v, c) in votes) {
                if (c > bestCount) {
                    bestCount = c
                    best = v
                }
            }
            if (best.size > 0) {
                rolesOut.add(role, best)
            }
        }
        // base_cast 兜底
        match (baseCast) {
            case Some(bc) =>
                for ((k, v) in bc.roles) {
                    if (!rolesOut.contains(k)) {
                        rolesOut.add(k, v)
                    }
                }
            case None => ()
        }
        // 用户固定优先
        for ((k, v) in this.mainRoles) {
            rolesOut.add(k, v)
        }
        var narratorOut = this.narrator
        if (narratorOut.size == 0) {
            var best = ""
            var bestCount = -1
            for ((v, c) in narratorVotes) {
                if (c > bestCount) {
                    bestCount = c
                    best = v
                }
            }
            if (best.size > 0) {
                narratorOut = best
            }
        }
        if (narratorOut.size == 0 && rolesOut.contains("旁白")) {
            narratorOut = "旁白"
        }
        var defaultOut = this.defaultVoice
        if (defaultOut.size == 0) {
            match (baseCast) {
                case Some(bc) =>
                    match (bc.defaultVoice) {
                        case Some(v) => defaultOut = v
                        case None => ()
                    }
                case None => ()
            }
        }
        castFromParts(rolesOut, if (narratorOut.size > 0) { Some(narratorOut) } else { None },
            if (defaultOut.size > 0) { Some(defaultOut) } else { None })
    }

    // 缓存上一次 ask 结果避免重复调用
    private var lastChunkHash: String = ""
    private var lastResult: Option<JsonObj> = None

    private func askChunkCache(chunk: String, voices: ArrayList<String>,
        pinned: HashMap<String, String>): Option<JsonObj> {
        let h = textFingerprint(chunk)
        if (h == this.lastChunkHash) {
            return this.lastResult
        }
        let r = this.askChunk(chunk, voices, pinned)
        this.lastChunkHash = h
        this.lastResult = r
        r
    }
}

func castFromParts(roles: HashMap<String, String>, narrator: Option<String>,
    defaultVoice: Option<String>): Cast {
    var sb = StringBuilder()
    sb.append("roles:\n")
    for ((k, v) in roles) {
        sb.append("  ${k}: ${v}\n")
    }
    match (narrator) {
        case Some(n) => sb.append("narrator: ${n}\n")
        case None => ()
    }
    match (defaultVoice) {
        case Some(d) => sb.append("default: ${d}\n")
        case None => ()
    }
    Cast.fromPartsDirect(roles, narrator, defaultVoice)
}

// ================================ 候选召回 ================================

// 言说动词（长的在前）
let SAY_VERBS: ArrayList<String> = buildSayVerbs()

func buildSayVerbs(): ArrayList<String> {
    let l = ArrayList<String>()
    for (v in ["说道", "问道", "答道", "喊道", "叫道", "笑道", "哭道", "骂道", "吼道", "嚷道",
        "叹道", "应道", "喝道", "低声道", "沉声道", "冷冷道", "淡淡道", "轻声道", "怒道",
        "急道", "解释道", "回答道", "反问", "追问", "插嘴", "嘀咕", "嘟囔", "呢喃", "喃喃",
        "低语", "开口", "补充", "说", "道", "问", "答", "喊", "叫", "笑", "吼", "嚷", "骂",
        "叹", "应"]) {
        l.add(v)
    }
    l
}

// 动作类归属语
let ACTION_VERBS: ArrayList<String> = buildActionVerbs()

func buildActionVerbs(): ArrayList<String> {
    let l = ArrayList<String>()
    for (v in ["点头", "摇头", "皱眉", "挑眉", "撇嘴", "耸肩", "叹气", "冷笑", "苦笑", "沉默",
        "想了想", "顿了顿", "摆手", "招手", "转身", "抬头", "低头"]) {
        l.add(v)
    }
    l
}

// 全部锚点动词（长在前）
let DISCOVER_VERBS: ArrayList<String> = buildDiscoverVerbs()

func buildDiscoverVerbs(): ArrayList<String> {
    let l = ArrayList<String>()
    for (v in ACTION_VERBS) {
        l.add(v)
    }
    for (v in SAY_VERBS) {
        l.add(v)
    }
    // 长度降序（等价于正则交替优先）
    var i = 1
    while (i < l.size) {
        var j = i
        while (j > 0 && l[j - 1].toRuneArray().size < l[j].toRuneArray().size) {
            let t = l[j - 1]
            l[j - 1] = l[j]
            l[j] = t
            j -= 1
        }
        i += 1
    }
    l
}

func isDiscoverBoundary(r: Rune): Bool {
    let s = "，。！？；：、\n\r\t 　“”\"「」『』‘’（）()【】〖〗…—～·,.;:!?[]{}<>"
    for (b in s.toRuneArray()) {
        if (b == r) {
            return true
        }
    }
    false
}

// 从 pos 向左扫到标点边界，返回紧邻汉字段（最多 limit 字）
public func leftSegment(rs: Array<Rune>, pos: Int64, limit!: Int64 = 12): Array<Rune> {
    let start = if (pos - limit > 0) { pos - limit } else { 0 }
    var i = pos
    while (i > start && !isDiscoverBoundary(rs[i - 1])) {
        i -= 1
    }
    let out = ArrayList<Rune>()
    var k = i
    while (k < pos) {
        if (isHanziRune(rs[k])) {
            out.add(rs[k])
        }
        k += 1
    }
    out.toArray()
}

public struct Candidate {
    public let name: String
    public let count: Int64
    public let chapters: Int64
    public let context: String
    public let score: Float64

    public init(name: String, count: Int64, chapters: Int64, context: String, score: Float64) {
        this.name = name
        this.count = count
        this.chapters = chapters
        this.context = context
        this.score = score
    }
}

// 在整本书里召回候选角色名，按「次数 × 跨章覆盖」降序
public func discoverCandidates(chapters: ArrayList<String>, maxPrefix!: Int64 = 6,
    maxLookback!: Int64 = 12, fragmentRatio!: Float64 = 3.0, minCount!: Int64 = 1,
    minChapters!: Int64 = 1, contextChars!: Int64 = 100): ArrayList<Candidate> {
    let texts = ArrayList<String>()
    for (c in chapters) {
        if (c.size > 0) {
            texts.add(c)
        }
    }
    if (texts.size == 0) {
        return ArrayList<Candidate>()
    }
    let counts = HashMap<String, Int64>()
    let seenChapters = HashMap<String, HashSet<Int64>>()
    let contexts = HashMap<String, String>()
    for (idx in 0..texts.size) {
        let rs = texts[idx].toRuneArray()
        let spans = findQuoteSpansText(rs)
        var pos = 0
        while (pos < rs.size) {
            // 引号内跳过
            var inQuote = false
            for ((s, e) in spans) {
                if (pos >= s && pos < e) {
                    inQuote = true
                    break
                }
            }
            if (!inQuote) {
                // 锚点动词匹配（长在前）
                var matchedLen = 0
                for (v in DISCOVER_VERBS) {
                    let vrs = v.toRuneArray()
                    if (pos + vrs.size <= rs.size) {
                        var m = true
                        for (k in 0..vrs.size) {
                            if (rs[pos + k] != vrs[k]) {
                                m = false
                                break
                            }
                        }
                        if (m) {
                            matchedLen = vrs.size
                            break
                        }
                    }
                }
                if (matchedLen > 0) {
                    let seg = leftSegment(rs, pos, limit: maxLookback)
                    if (seg.size >= 2) {
                        let maxK = if (seg.size < maxPrefix) { seg.size } else { maxPrefix }
                        var k = 2
                        while (k <= maxK) {
                            let name = runesToStringText(seg.toArray()[0..k])
                            match (counts.get(name)) {
                                case Some(c) => counts.add(name, c + 1)
                                case None => counts.add(name, 1)
                            }
                            match (seenChapters.get(name)) {
                                case Some(set) => set.add(Int64(idx))
                                case None =>
                                    let set = HashSet<Int64>()
                                    set.add(Int64(idx))
                                    seenChapters.add(name, set)
                            }
                            if (!contexts.contains(name)) {
                                contexts.add(name, contextAround(rs, pos, k, contextChars))
                            }
                            k += 1
                        }
                    }
                    pos += matchedLen
                    continue
                }
            }
            pos += 1
        }
    }
    let totalChapters = Int64(texts.size)
    let out = ArrayList<Candidate>()
    for ((name, count) in counts) {
        if (count < minCount) {
            continue
        }
        // 真前缀压倒性占优 → 碎片
        var isFragment = false
        let nameRunes = name.toRuneArray()
        var k = 2
        while (k < nameRunes.size) {
            let prefix = runesToStringText(nameRunes.toArray()[0..k])
            let pc = match (counts.get(prefix)) {
                case Some(c) => c
                case None => 0
            }
            if (Float64(pc) >= Float64(count) * fragmentRatio) {
                isFragment = true
                break
            }
            k += 1
        }
        if (isFragment) {
            continue
        }
        let chaptersHit = match (seenChapters.get(name)) {
            case Some(set) => Int64(set.size)
            case None => 0
        }
        if (chaptersHit < minChapters) {
            continue
        }
        let score = Float64(count) * (1.0 + Float64(chaptersHit) / Float64(totalChapters))
        let ctx = match (contexts.get(name)) {
            case Some(c) => c
            case None => ""
        }
        out.add(Candidate(name, count, chaptersHit, ctx, score))
    }
    // 排序：分数降序 → 次数降序 → 名字长度降序 → 字典序
    var i = 1
    while (i < out.size) {
        var j = i
        while (j > 0) {
            let a = out[j - 1]
            let b = out[j]
            var valLess = a.score > b.score
            if (a.score == b.score) {
                if (a.count == b.count) {
                    if (a.name.toRuneArray().size == b.name.toRuneArray().size) {
                        valLess = a.name > b.name
                    } else {
                        valLess = a.name.toRuneArray().size < b.name.toRuneArray().size
                    }
                } else {
                    valLess = a.count < b.count
                }
            }
            if (valLess) {
                out[j - 1] = b
                out[j] = a
            } else {
                break
            }
            j -= 1
        }
        i += 1
    }
    out
}

func contextAround(rs: Array<Rune>, pos: Int64, nameLen: Int64, width: Int64): String {
    if (width <= 0) {
        return ""
    }
    let lead = if (width / 5 > 20) { 20 } else { if (width / 5 < 8) { 8 } else { width / 5 } }
    var start = pos - nameLen - lead
    if (start < 0) {
        start = 0
    }
    var end = start + width
    if (end > rs.size) {
        end = rs.size
    }
    if (end - start < width) {
        start = end - width
        if (start < 0) {
            start = 0
        }
    }
    var sb = StringBuilder()
    var k = start
    while (k < end) {
        if (rs[k] == r'\r') {
            k += 1
            continue
        }
        if (rs[k] == r'\n' || rs[k] == r'　') {
            sb.append(' ')
        } else {
            sb.append(rs[k])
        }
        k += 1
    }
    trimSpaces(sb.toString())
}

// 渲染 cast 候选草案
public func renderDraft(candidates: ArrayList<Candidate>, limit!: Option<Int64> = None,
    title!: String = "cast 候选草案"): String {
    let shown = ArrayList<Candidate>()
    match (limit) {
        case Some(n) =>
            var i = 0
            while (i < candidates.size && Int64(i) < n) {
                shown.add(candidates[i])
                i += 1
            }
        case None =>
            for (c in candidates) {
                shown.add(c)
            }
    }
    var frequent = 0
    for (c in candidates) {
        if (c.count >= 3 && c.chapters >= 2) {
            frequent += 1
        }
    }
    let lines = ArrayList<String>()
    lines.add("# ${title}（由 `ppc ai discover` 生成，音色需人工填写后才生效）")
    lines.add("# 证据 = 原文中一次「名字 + 言说/动作动词」的片段，仅作判断参考，不写入正文。")
    lines.add("# 候选 ${candidates.size} 个（其中出现 ≥3 次且跨 ≥2 章：${frequent} 个）；下列 ${shown.size} 个按「出现次数 × 跨章覆盖」排序。")
    lines.add("# 只写关键角色即可：未登记的角色由音色兜底策略处理，不必写全。")
    lines.add("")
    lines.add("roles: {}")
    lines.add("")
    for (c in shown) {
        lines.add("# ${c.name}\t${c.count} 次 / ${c.chapters} 章\t「${c.context}」")
    }
    stringJoinText(lines, "\n") + "\n"
}

// indexOf 返回 Option 的辅助封装
func findFrom(haystack: String, needle: String, from: Int64): Option<Int64> {
    let hr = haystack.toRuneArray()
    let nr = needle.toRuneArray()
    if (nr.size == 0 || hr.size < nr.size) {
        return None
    }
    var i = from
    while (i + nr.size <= hr.size) {
        var ok = true
        for (k in 0..nr.size) {
            if (hr[i + k] != nr[k]) {
                ok = false
                break
            }
        }
        if (ok) {
            return Some(i)
        }
        i += 1
    }
    None
}

func lastIndexOfStr(haystack: String, needle: String): Option<Int64> {
    let hr = haystack.toRuneArray()
    let nr = needle.toRuneArray()
    if (nr.size == 0 || hr.size < nr.size) {
        return None
    }
    var i = hr.size - nr.size
    while (i >= 0) {
        var ok = true
        for (k in 0..nr.size) {
            if (hr[i + k] != nr[k]) {
                ok = false
                break
            }
        }
        if (ok) {
            return Some(i)
        }
        i -= 1
    }
    None
}

// 读取输入流全部字节
func readAllBytes(stream: InputStream): Array<Byte> {
    let out = ArrayList<Byte>()
    let buf = Array<Byte>(8192, { _: Int64 => 0u8 })
    while (true) {
        let n = stream.read(buf)
        if (n <= 0) {
            break
        }
        for (i in 0..n) {
            out.add(buf[i])
        }
    }
    out.toArray()
}
