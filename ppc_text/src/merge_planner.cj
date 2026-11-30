package ppc_text

/*
 * token 预算规划（M3 / T3.4）与合并计划器（M3 / T3.4）。
 *
 * 对齐 Python: src/text/token_budget.py、src/text/merge_planner.py。
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.math.ceil

// ================================ token 预算 ================================

// 单条消息的信封开销（保守取 8）
const MESSAGE_OVERHEAD: Int64 = 8

func isCjkRune(r: Rune): Bool {
    let c = UInt32(r)
    (c >= 0x4e00u32 && c <= 0x9fffu32) || (c >= 0x3040u32 && c <= 0x30ffu32) ||
        (c >= 0xac00u32 && c <= 0xd7afu32)
}

// 估算一段文本的 token 数（保守：中文 1 字 1 token，ASCII 4 字符 1 token）
public func estimateTokens(text: String): Int64 {
    if (text.size == 0) {
        return 0
    }
    let rs = text.toRuneArray()
    var cjk = 0
    var latin = 0
    var inLatinRun = false
    for (r in rs) {
        if (isCjkRune(r)) {
            cjk += 1
            inLatinRun = false
        } else if (isAsciiAlnumRune(r) || r == r'_') {
            latin += 1
            inLatinRun = true
        } else {
            inLatinRun = false
        }
    }
    // latin 连续串按 4 字符/token；上面对 run 的统计以字符数近似（与 Python 逐串 ceil 等价总量略保守）
    let other = rs.size - cjk - latin
    cjk + ceil(Int64(latin), 4) + ceil(Int64(other), 2) + MESSAGE_OVERHEAD
}

// token 预算能装多少中文字（0.9 字/token 余量）
public func charsForTokens(tokens: Int64): Int64 {
    if (tokens <= 0) {
        return 0
    }
    Int64(Float64(tokens) * 0.9)
}

// 由 token 预算推导出的批次方案
public struct ContextPlan {
    public let totalItems: Int64
    public let itemsPerCall: Int64
    public let calls: Int64
    public let contextChars: Int64
    public let inputTokensPerCall: Int64
    public let outputTokensPerCall: Int64

    public init(totalItems: Int64, itemsPerCall: Int64, calls: Int64, contextChars: Int64,
        inputTokensPerCall: Int64, outputTokensPerCall: Int64) {
        this.totalItems = totalItems
        this.itemsPerCall = itemsPerCall
        this.calls = calls
        this.contextChars = contextChars
        this.inputTokensPerCall = inputTokensPerCall
        this.outputTokensPerCall = outputTokensPerCall
    }
}

public func planContext(totalItems: Int64, maxInputTokens: Int64, maxOutputTokens: Int64,
    staticPromptTokens!: Int64 = 800, itemOverheadTokens!: Int64 = 12,
    outputTokensPerItem!: Int64 = 40, reasoningReserveTokens!: Int64 = 600,
    minContextChars!: Int64 = 40, maxContextChars!: Int64 = 300,
    maxItemsPerCall!: Option<Int64> = None): ContextPlan {
    if (totalItems <= 0) {
        return ContextPlan(0, 0, 0, 0, 0, 0)
    }
    let usableOutput = if (maxOutputTokens - reasoningReserveTokens > 200) {
        maxOutputTokens - reasoningReserveTokens
    } else {
        200
    }
    let perItem = if (outputTokensPerItem > 1) { outputTokensPerItem } else { 1 }
    var itemsPerCall = usableOutput / perItem
    if (itemsPerCall < 1) {
        itemsPerCall = 1
    }
    match (maxItemsPerCall) {
        case Some(m) =>
            if (m < itemsPerCall) {
                itemsPerCall = if (m < 1) { 1 } else { m }
            }
        case None => ()
    }
    if (itemsPerCall > totalItems) {
        itemsPerCall = totalItems
    }
    let calls = ceil(totalItems, itemsPerCall)
    let availInput = if (maxInputTokens - staticPromptTokens > 1000) {
        maxInputTokens - staticPromptTokens
    } else {
        1000
    }
    var perItemTokens = availInput / itemsPerCall - itemOverheadTokens
    if (perItemTokens < 0) {
        perItemTokens = 0
    }
    var contextChars = charsForTokens(perItemTokens)
    if (contextChars < minContextChars) {
        contextChars = minContextChars
    }
    if (contextChars > maxContextChars) {
        contextChars = maxContextChars
    }
    ContextPlan(totalItems, itemsPerCall, calls, contextChars,
        itemsPerCall * (contextChars + itemOverheadTokens), itemsPerCall * outputTokensPerItem)
}

func ceil(a: Int64, b: Int64): Int64 {
    if (b <= 0) {
        return 0
    }
    (a + b - 1) / b
}

// ================================ 合并计划器 ================================

// 传输层单连接负载上限
public const CONNECTION_BYTES: Int64 = 4096

// 预估 N 字节文本需要多少条连接
public func connectionCount(nbytes: Int64): Int64 {
    if (nbytes <= 0) {
        return 0
    }
    let c = ceil(nbytes, CONNECTION_BYTES)
    if (c < 1) {
        1
    } else {
        c
    }
}

// 一批待合成的片段
public struct MergedRequest {
    public let voice: String
    public let pieceIndices: ArrayList<Int64>
    public let pieces: ArrayList<String>
    public let mergedText: String

    init(voice: String, pieceIndices: ArrayList<Int64>, pieces: ArrayList<String>,
        mergedText: String) {
        this.voice = voice
        this.pieceIndices = pieceIndices
        this.pieces = pieces
        this.mergedText = mergedText
    }

    public func pieceCount(): Int64 {
        Int64(this.pieceIndices.size)
    }

    public func isMerged(): Bool {
        this.pieceIndices.size > 1
    }
}

// 合并计划 + 统计
public class MergePlan {
    public let requests: ArrayList<MergedRequest>
    public let segmentCount: Int64

    init(requests: ArrayList<MergedRequest>, segmentCount: Int64) {
        this.requests = requests
        this.segmentCount = segmentCount
    }

    public func requestCount(): Int64 {
        Int64(this.requests.size)
    }

    public func saved(): Int64 {
        this.segmentCount - this.requestCount()
    }

    public func savedRatio(): Float64 {
        if (this.segmentCount <= 0) {
            return 0.0
        }
        Float64(this.saved()) / Float64(this.segmentCount)
    }

    public func mergedRequests(): Int64 {
        var c = 0
        for (r in this.requests) {
            if (r.isMerged()) {
                c += 1
            }
        }
        c
    }
}

public enum MergeScope {
    | Pool
    | Adjacent
}

struct MergeEntry {
    let index: Int64
    let text: String
    let voice: String
    let runes: Int64
    let bytes: Int64

    init(index: Int64, text: String, voice: String, runes: Int64, bytes: Int64) {
        this.index = index
        this.text = text
        this.voice = voice
        this.runes = runes
        this.bytes = bytes
    }
}

func utf8Len(s: String): Int64 {
    var sb = StringBuilder()
    sb.append(s)
    Int64(s.toArray().size)
}

// 把同音色片段流按预算切成若干批
func batchStream(entries: ArrayList<MergeEntry>, maxChars: Int64, maxBytes: Int64,
    maxPieces: Int64, onlyShort: Bool): ArrayList<MergedRequest> {
    let requests = ArrayList<MergedRequest>()
    var buf = ArrayList<MergeEntry>()
    var bufChars = 0
    var bufBytes = 0
    let joinerBytes = Int64("\n".toArray().size)
    let joinerChars = Int64("\n".toRuneArray().size)

    func flush(): Unit {
        if (buf.size == 0) {
            return
        }
        let idxs = ArrayList<Int64>()
        let pieces = ArrayList<String>()
        var text = StringBuilder()
        for (i in 0..buf.size) {
            if (i > 0) {
                text.append("\n")
            }
            idxs.add(buf[i].index)
            pieces.add(buf[i].text)
            text.append(buf[i].text)
        }
        requests.add(MergedRequest(buf[0].voice, idxs, pieces, text.toString()))
        buf = ArrayList<MergeEntry>()
        bufChars = 0
        bufBytes = 0
    }

    for (entry in entries) {
        let tooBig = entry.runes > maxChars || entry.bytes > maxBytes
        let mergedBytes = bufBytes + joinerBytes + entry.bytes
        let savesConnection = connectionCount(mergedBytes) <
            (connectionCount(bufBytes) + connectionCount(entry.bytes))
        var canJoin = false
        if (buf.size > 0 && !tooBig && Int64(buf.size) < maxPieces &&
            bufChars + entry.runes + joinerChars <= maxChars && mergedBytes <= maxBytes &&
            (savesConnection || !onlyShort)) {
            canJoin = true
        }
        if (canJoin) {
            buf.add(entry)
            bufChars += entry.runes + joinerChars
            bufBytes += entry.bytes + joinerBytes
            continue
        }
        flush()
        buf.add(entry)
        bufChars = entry.runes
        bufBytes = entry.bytes
        if (tooBig) {
            flush()
        }
    }
    flush()
    requests
}

// 把 (segments, voices) 编成合并批次
public func planMerge(segments: ArrayList<String>, voices: ArrayList<String>,
    maxChars!: Int64 = 1300, maxBytes!: Int64 = 4000, maxPieces!: Int64 = 64,
    onlyShort!: Bool = true, scope!: MergeScope = MergeScope.Pool): MergePlan {
    if (segments.size != voices.size) {
        throw IllegalArgumentException("segments(${segments.size}) 与 voices(${voices.size}) 长度不一致")
    }
    let mc = if (maxChars < 1) { 1 } else { maxChars }
    let mb = if (maxBytes < 1) { 1 } else { maxBytes }
    let mp = if (maxPieces < 1) { 1 } else { maxPieces }

    let entries = ArrayList<MergeEntry>()
    for (i in 0..segments.size) {
        let t = trimSpaces(segments[i])
        if (t.size == 0) {
            continue
        }
        entries.add(MergeEntry(Int64(i), t, voices[i], Int64(t.toRuneArray().size), utf8Len(t)))
    }

    let streams = ArrayList<ArrayList<MergeEntry>>()
    match (scope) {
        case MergeScope.Pool =>
            // 按音色分池，保持「音色首次出现」与「池内原始顺序」
            let poolOrder = ArrayList<String>()
            let pools = HashMap<String, ArrayList<MergeEntry>>()
            for (e in entries) {
                match (pools.get(e.voice)) {
                    case Some(l) => l.add(e)
                    case None =>
                        let l = ArrayList<MergeEntry>()
                        l.add(e)
                        pools.add(e.voice, l)
                        poolOrder.add(e.voice)
                }
            }
            for (v in poolOrder) {
                streams.add(pools.get(v).getOrThrow())
            }
        case MergeScope.Adjacent => ()
        var current = ArrayList<MergeEntry>()
        for (e in entries) {
            if (current.size > 0 && current[0].voice != e.voice) {
                streams.add(current)
                current = ArrayList<MergeEntry>()
            }
            current.add(e)
        }
        if (current.size > 0) {
            streams.add(current)
        }
    }

    let requests = ArrayList<MergedRequest>()
    for (stream in streams) {
        let rs = batchStream(stream, mc, mb, mp, onlyShort)
        for (r in rs) {
            requests.add(r)
        }
    }
    MergePlan(requests, Int64(entries.size))
}
