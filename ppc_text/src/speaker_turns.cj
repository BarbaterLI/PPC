package ppc_text

/*
 * 说话人轮次切分（M3 / T3.2）。
 *
 * 对齐 Python: src/text/speaker_turns.py。
 *  - 引号定界： “” 「」 『』 "" ‘’
 *  - 归因链：前向标签 → 后向动词 → 破折号 → 冒号直述 → 代词/连续引号继承 → 旁白
 *  - Python 版依赖正则负向后顾 (?<![一-龥])，仓颉 std.regex 不支持，
 *    此处以 rune 扫描 + 手工回溯完整复刻其匹配语义（含 _V 的贪婪/非贪婪顺序）。
 */

import std.collection.ArrayList
import std.collection.HashSet

// ================================ 常量 ================================

// 引号定界符（开, 闭）
public let QUOTE_PAIRS: ArrayList<(String, String)> = buildQuotePairs()

func buildQuotePairs(): ArrayList<(String, String)> {
    let l = ArrayList<(String, String)>()
    for (p in [("“", "”"), ("「", "」"), ("『", "』"), ("\"", "\""), ("‘", "’")]) {
        l.add(p)
    }
    return l
}

func buildOpenSet(): HashSet<Rune> {
    let s = HashSet<Rune>()
    for ((o, _) in QUOTE_PAIRS) {
        s.add(o.toRuneArray()[0])
    }
    return s
}

func closeForOpen(r: Rune): Option<Rune> {
    for ((o, c) in QUOTE_PAIRS) {
        if (o.toRuneArray()[0] == r) {
            return Some(c.toRuneArray()[0])
        }
    }
    return None
}

// 说话动词（顺序即正则交替顺序，必须保持）
public let SPEECH_VERBS: ArrayList<String> = buildSpeechVerbs()

func buildSpeechVerbs(): ArrayList<String> {
    let l = ArrayList<String>()
    let verbs: Array<String> = ["说道", "说", "道", "喊", "叫", "问", "答", "吼", "嚷", "唱",
        "嘟囔", "呢喃", "喃喃", "低语", "叹息", "叹道", "笑道", "哭道", "骂", "喝道",
        "嚷道", "应道", "附和", "打断", "解释", "回答", "反问", "质问", "冷冷道", "淡淡道",
        "沉声", "道歉", "怒道", "喝问", "咽声", "哽咽", "沙哑", "轻声", "低声", "高声",
        "急道", "忙道", "连声", "摇头道", "沉吟", "开口", "接话", "插话", "嘀咕", "嘟哝",
        "咆哮", "怒吼", "喝斥", "斥道", "啐道", "哼道", "哦道", "咦道", "笑", "哭"]
    for (v in verbs) {
        l.add(v)
    }
    return l
}

let PRONOUNS: ArrayList<String> = buildPronouns()

func buildPronouns(): ArrayList<String> {
    let l = ArrayList<String>()
    for (p in ["他", "她", "那人", "对方", "少年", "少女", "男子", "女子"]) {
        l.add(p)
    }
    return l
}

// 句末边界（限定「紧邻」上下文的搜索窗口）
func isSentEndRune(r: Rune): Bool {
    r == r'。' || r == r'！' || r == r'？' || r == r'；' || r == r'…' || r == r'\n'
}

func isHanziRune(r: Rune): Bool {
    let c = UInt32(r)
    c >= 0x4e00u32 && c <= 0x9fa5u32 // [一-龥]
}

func isLeadingPunctRune(r: Rune): Bool {
    // [，、。！？…\s]
    r == r'，' || r == r'、' || r == r'。' || r == r'！' || r == r'？' || r == r'…' ||
        r == r' ' || r == r'\t' || r == r'\n' || r == r'\r' || r == r'\v' || r == r'\f'
}

// ================================ Utterance ================================

public struct Utterance {
    public let speaker: Option<String> // None → 旁白
    public let text: String

    public init(speaker: Option<String>, text: String) {
        this.speaker = speaker
        this.text = text
    }
}

// ================================ 动词短语匹配 ================================

/*
 * 在 rs[from..] 处匹配 _V = (?:着|了|地)? + [一-龥]{0,3}? + 动词。
 * 返回全部可行解的长度（按正则回溯偏好顺序排列：先带前缀后不带、manner 升序）。
 * 复刻 Python regex 语义：
 *   - (?:着|了|地)? 贪婪：能匹配前缀先匹配前缀
 *   - {0,3}? 非贪婪：manner 从 0 试到 3
 *   - 动词交替：按 SPEECH_VERBS 顺序取第一个命中（同位置可命中多个长度）
 */
func verbPhraseLengths(rs: Array<Rune>, from: Int64): ArrayList<Int64> {
    let out = ArrayList<Int64>()
    let n = rs.size
    var hasPrefix = false
    if (from < n && (rs[from] == r'着' || rs[from] == r'了' || rs[from] == r'地')) {
        hasPrefix = true
    }
    // 带前缀分支（贪婪优先）
    if (hasPrefix) {
        collectVerbCombos(rs, from + 1, 1, out)
    }
    // 不带前缀分支
    collectVerbCombos(rs, from, 0, out)
    return out
}

// 枚举 manner(0..3) + 动词 组合，base 为偏移（0 或 1）
func collectVerbCombos(rs: Array<Rune>, pos: Int64, base: Int64, out: ArrayList<Int64>) {
    let n = rs.size
    for (manner in 0..4) {
        let vp = pos + Int64(manner)
        // manner 各字符必须是汉字
        var mannerOk = true
        var k = pos
        while (k < vp) {
            if (k >= n || !isHanziRune(rs[k])) {
                mannerOk = false
                break
            }
            k += 1
        }
        if (!mannerOk) {
            continue
        }
        if (vp >= n) {
            continue
        }
        // 动词交替：按顺序，同一位置多个命中长度全部收集（供回溯）
        for (v in SPEECH_VERBS) {
            let vrs = v.toRuneArray()
            if (vp + vrs.size > n) {
                continue
            }
            var isM = true
            for (i in 0..vrs.size) {
                if (rs[vp + i] != vrs[i]) {
                    isM = false
                    break
                }
            }
            if (isM) {
                out.add(base + Int64(manner) + vrs.size)
            }
        }
    }
}

// ================================ 角色匹配器 ================================

public class RoleMatcher {
    // 长角色名优先（对齐 Python sorted(key=len, reverse=True)）
    public let roles: ArrayList<String>
    private let roleRunes: ArrayList<Array<Rune>>

    public init(roles: ArrayList<String>) {
        let seen = HashSet<String>()
        let uniq = ArrayList<String>()
        for (r in roles) {
            if (r.size > 0 && !seen.contains(r)) {
                seen.add(r)
                uniq.add(r)
            }
        }
        // 稳定排序：长度降序
        let sorted = ArrayList<String>()
        for (u in uniq) {
            sorted.add(u)
        }
        var i = 1
        while (i < sorted.size) {
            var j = i
            while (j > 0 && sorted[j - 1].toRuneArray().size < sorted[j].toRuneArray().size) {
                let t = sorted[j - 1]
                sorted[j - 1] = sorted[j]
                sorted[j] = t
                j -= 1
            }
            i += 1
        }
        this.roles = sorted
        this.roleRunes = ArrayList<Array<Rune>>()
        for (r in sorted) {
            this.roleRunes.add(r.toRuneArray())
        }
    }

    // rs[at..] 是否以该角色开头
    func roleAt(rs: Array<Rune>, roleIdx: Int64, at: Int64): Bool {
        let rr = this.roleRunes[roleIdx]
        if (at + rr.size > rs.size) {
            return false
        }
        for (i in 0..rr.size) {
            if (rs[at + i] != rr[i]) {
                return false
            }
        }
        true
    }

    // 负向后顾：位置 0 或前一字符不是汉字
    func lookbehindOk(rs: Array<Rune>, at: Int64): Bool {
        at == 0 || !isHanziRune(rs[at - 1])
    }

    /*
     * A1/A2：window 尾部判定「角色 + 可选动词短语 + 分隔符 + 结束」。
     * seps：A1 为 [:：]，A2 为 [，,]（A2 要求动词必选）。
     */
    func labelBefore(window: String, requireVerb: Bool): Option<String> {
        let wTrim = trimSpaces(window)
        if (wTrim.size == 0 || this.roles.size == 0) {
            return None
        }
        let rs = wTrim.toRuneArray()
        let n = rs.size
        if (n == 0) {
            return None
        }
        let last = rs[n - 1]
        let isColon = last == r':' || last == r'：'
        let isComma = last == r'，' || last == r','
        let badTail = if (requireVerb) { !isComma } else { !isColon }
        if (badTail) {
            return None
        }
        // 从左到右扫描起点（对齐 re.search 最左匹配）
        var i = 0
        while (i < n - 1) {
            for (ri in 0..this.roles.size) {
                if (!this.roleAt(rs, ri, i)) {
                    continue
                }
                if (!this.lookbehindOk(rs, i)) {
                    continue
                }
                let after = i + this.roleRunes[ri].size
                // 动词短语 + 分隔符 + 结束
                let vLens = verbPhraseLengths(rs, after)
                for (v in vLens) {
                    let k = after + v
                    if (k == n - 1) {
                        return Some(this.roles[ri])
                    }
                }
                // 动词可省（A1）时：直接跟冒号
                if (!requireVerb && after == n - 1) {
                    return Some(this.roles[ri])
                }
            }
            i += 1
        }
        return None
    }

    // Form B：window 以 动词+(:或，) 结尾 → 取最右已登记角色
    func formBLabel(window: String): Option<String> {
        let w = trimSpaces(window)
        if (w.size == 0 || this.roles.size == 0) {
            return None
        }
        let rs = w.toRuneArray()
        let n = rs.size
        if (n == 0) {
            return None
        }
        let last = rs[n - 1]
        if (!(last == r':' || last == r'：' || last == r'，' || last == r',')) {
            return None
        }
        // 找某个起点 i：_V 从 i 开始恰好结束于 n-1
        var i = 0
        var verbStart = -1
        while (i < n - 1) {
            let lens = verbPhraseLengths(rs, i)
            for (v in lens) {
                if (i + v == n - 1) {
                    verbStart = Int64(i)
                    break
                }
            }
            if (verbStart >= 0) {
                break
            }
            i += 1
        }
        if (verbStart < 0) {
            return None
        }
        // 取 window 内最右的角色
        var lastRole: Option<String> = None
        var j = 0
        while (j < verbStart) {
            for (ri in 0..this.roles.size) {
                if (this.roleAt(rs, ri, j) && this.lookbehindOk(rs, j)) {
                    lastRole = Some(this.roles[ri])
                }
            }
            j += 1
        }
        return lastRole
    }

    // 后向归因：window 开头「(标点)* 角色 + 动词短语」
    func verbAfter(window: String): Option<String> {
        if (this.roles.size == 0) {
            return None
        }
        let rs = window.toRuneArray()
        let n = rs.size
        var k = 0
        while (k < n && isLeadingPunctRune(rs[k])) {
            k += 1
        }
        for (ri in 0..this.roles.size) {
            if (!this.roleAt(rs, ri, k)) {
                continue
            }
            let after = k + this.roleRunes[ri].size
            let lens = verbPhraseLengths(rs, after)
            if (lens.size > 0) {
                return Some(this.roles[ri])
            }
        }
        return None
    }

    // 破折号标签：——角色：
    func dashLabel(window: String): Option<String> {
        if (this.roles.size == 0) {
            return None
        }
        let rs = window.toRuneArray()
        let n = rs.size
        var i = 0
        while (i < n) {
            // 1-2 个破折号字符
            if (!(rs[i] == r'—' || rs[i] == r'–' || rs[i] == r'-')) {
                i += 1
                continue
            }
            // 贪婪：先试 2 个
            let dashLens: Array<Int64> = if (i + 1 < n &&
                (rs[i + 1] == r'—' || rs[i + 1] == r'–' || rs[i + 1] == r'-')) { [2, 1] } else { [1] }
            for (dl in dashLens) {
                var q = i + dl
                // \s* 后接角色（贪心跳过空白，逐步回退）
                while (q <= n) {
                    var matched = false
                    for (ri in 0..this.roles.size) {
                        if (this.roleAt(rs, ri, q) && this.lookbehindOk(rs, q)) {
                            return Some(this.roles[ri])
                        }
                    }
                    if (q < n && (rs[q] == r' ' || rs[q] == r'\t' || rs[q] == r'\n' || rs[q] == r'\r')) {
                        q += 1
                    } else {
                        break
                    }
                }
            }
            i += 1
        }
        return None
    }

    // 代词后向：「，他/她/那人… + 动词」 → 返回 true（走继承）
    func pronounAfter(window: String): Bool {
        let rs = window.toRuneArray()
        let n = rs.size
        var k = 0
        // [，、。]? \s*
        if (k < n && (rs[k] == r'，' || rs[k] == r'、' || rs[k] == r'。')) {
            k += 1
        }
        while (k < n && (rs[k] == r' ' || rs[k] == r'\t' || rs[k] == r'\n' || rs[k] == r'\r')) {
            k += 1
        }
        for (p in PRONOUNS) {
            let prs = p.toRuneArray()
            if (k + prs.size > n) {
                continue
            }
            var ok = true
            for (i in 0..prs.size) {
                if (rs[k + i] != prs[i]) {
                    ok = false
                    break
                }
            }
            if (ok) {
                let lens = verbPhraseLengths(rs, k + prs.size)
                if (lens.size > 0) {
                    return true
                }
            }
        }
        return false
    }

    // 冒号直述标签：扫描「角色 + 可选动词短语 + 冒号」（非锚定，左优先）
    // 返回 (label_start, body_start=冒号后, role)
    func findColonLabels(rs: Array<Rune>, insideSpans: ArrayList<(Int64, Int64)>): ArrayList<(Int64, Int64, String)> {
        let labels = ArrayList<(Int64, Int64, String)>()
        if (this.roles.size == 0) {
            return labels
        }
        let n = rs.size
        var i = 0
        while (i < n) {
            var hitEnd = -1
            var hitRole = -1
            for (ri in 0..this.roles.size) {
                if (!this.roleAt(rs, ri, i) || !this.lookbehindOk(rs, i)) {
                    continue
                }
                let after = i + this.roleRunes[ri].size
                // 动词短语（回溯偏好序）后跟冒号；或直接冒号
                let lens = verbPhraseLengths(rs, after)
                for (v in lens) {
                    let k = after + v
                    if (k < n && (rs[k] == r':' || rs[k] == r'：')) {
                        hitEnd = k + 1
                        hitRole = Int64(ri)
                        break
                    }
                }
                if (hitEnd < 0 && after < n && (rs[after] == r':' || rs[after] == r'：')) {
                    hitEnd = after + 1
                    hitRole = Int64(ri)
                }
                if (hitEnd >= 0) {
                    break
                }
            }
            if (hitEnd >= 0) {
                // 标签起点不在引号内
                if (!inSpans(i, insideSpans)) {
                    labels.add((Int64(i), hitEnd, this.roles[hitRole]))
                }
                i = hitEnd
            } else {
                i += 1
            }
        }
        return labels
    }
}

func inSpans(pos: Int64, spans: ArrayList<(Int64, Int64)>): Bool {
    for ((s, e) in spans) {
        if (pos >= s && pos < e) {
            return true
        }
    }
    false
}

/*
 * 对齐 Python _find_colon_labels 的 resolve 步骤：
 * 原始标签 (label_start, body_start, role) → 区域 (body_start, end)。
 * end = min(后续标签起点, body_start 之后的引号开, 段末换行)；无候选则文本末。
 * 标签文本本身留给旁白（由主流程 pos < body_start 自然归入旁白轮）。
 */
func resolveColonLabels(rs: Array<Rune>, raw: ArrayList<(Int64, Int64, String)>,
    quoteSpans: ArrayList<(Int64, Int64)>): ArrayList<(Int64, Int64, String)> {
    let n = rs.size
    let resolved = ArrayList<(Int64, Int64, String)>()
    for (idx in 0..raw.size) {
        let (labelStart, bodyStart, role) = raw[idx]
        var end = n
        // 后续标签起点
        for (j in (idx + 1)..raw.size) {
            let (ls, _, _) = raw[j]
            if (ls < end) {
                end = ls
            }
        }
        // body_start 之后的引号开
        for ((qs, _) in quoteSpans) {
            if (qs > bodyStart && qs < end) {
                end = qs
            }
        }
        // 段末换行（第一个 \n）
        var k = bodyStart
        while (k < n) {
            if (rs[k] == r'\n') {
                if (k < end) {
                    end = k
                }
                break
            }
            k += 1
        }
        if (end > bodyStart) {
            resolved.add((bodyStart, end, role))
        }
    }
    resolved
}

// ================================ 引号扫描 ================================

// 找全部配对引号区间 [open, close_end)
public func findQuoteSpansText(rs: Array<Rune>): ArrayList<(Int64, Int64)> {
    let spans = ArrayList<(Int64, Int64)>()
    let openSet = buildOpenSet()
    let n = rs.size
    var i = 0
    while (i < n) {
        let ch = rs[i]
        if (openSet.contains(ch)) {
            let close = closeForOpen(ch).getOrThrow()
            // 找下一个闭引号
            var j = i + 1
            var found = -1
            while (j < n) {
                if (rs[j] == close) {
                    found = j
                    break
                }
                j += 1
            }
            if (found < 0) {
                i += 1
                continue
            }
            spans.add((Int64(i), Int64(found + 1)))
            i = found + 1
            continue
        }
        i += 1
    }
    spans
}

// ================================ 窗口 ================================

func sentenceWindowBefore(rs: Array<Rune>, idx: Int64, maxChars!: Int64 = 24): Array<Rune> {
    var lo = idx
    var seen = 0
    while (lo > 0 && seen < maxChars) {
        if (isSentEndRune(rs[lo - 1])) {
            break
        }
        lo -= 1
        seen += 1
    }
    if (lo >= idx) {
        return Array<Rune>()
    }
    rs.toArray()[lo..idx]
}

func sentenceWindowAfter(rs: Array<Rune>, idx: Int64, maxChars!: Int64 = 24): Array<Rune> {
    var hi = idx
    let n = rs.size
    var seen = 0
    while (hi < n && seen < maxChars) {
        if (hi > idx && isSentEndRune(rs[hi])) {
            break
        }
        hi += 1
        seen += 1
    }
    if (idx >= hi) {
        return Array<Rune>()
    }
    rs.toArray()[idx..hi]
}

// ================================ 主流程 ================================

// 把文本切成说话人轮次；roles 为已登记角色名集合
public func splitSpeakerTurns(text: String, roles: ArrayList<String>): ArrayList<Utterance> {
    if (text.size == 0 || trimSpaces(text).size == 0) {
        return ArrayList<Utterance>()
    }
    let roleList = ArrayList<String>()
    for (r in roles) {
        if (r.size > 0) {
            roleList.add(r)
        }
    }
    let stripped = trimSpaces(text)
    if (roleList.size == 0) {
        let out = ArrayList<Utterance>()
        out.add(Utterance(None, stripped))
        return out
    }
    let matcher = RoleMatcher(roleList)
    let rs = text.toRuneArray()
    let n = rs.size
    let quoteSpans = findQuoteSpansText(rs)
    // 对齐 Python：colon 区域 = (body_start, end)，标签本身归旁白
    let labels = resolveColonLabels(rs, matcher.findColonLabels(rs, quoteSpans), quoteSpans)

    // 区域：(start, end, kind(0=quote,1=colon), speaker)
    let regions = ArrayList<(Int64, Int64, Int64, Option<String>)>()
    for ((s, e) in quoteSpans) {
        let speaker = attributeQuote(rs, s, e, matcher)
        regions.add((s, e, 0, speaker))
    }
    for ((s, e, role) in labels) {
        regions.add((s, e, 1, Some(role)))
    }
    // 排序：位置升序，同起点 quote 在前
    sortRegions(regions)
    let deduped = dropOverlaps(regions)

    // 补齐旁白 + 生成轮次 + 继承
    let turns = ArrayList<Utterance>()
    var pos = 0
    var lastSpoken: Option<String> = None
    for ((s, e, kind, payload) in deduped) {
        if (s > pos) {
            let nar = runesToStringText(rs.toArray()[pos..s])
            let narTrim = trimSpaces(nar)
            if (narTrim.size > 0) {
                turns.add(Utterance(None, narTrim))
            }
        }
        let piece = trimSpaces(runesToStringText(rs.toArray()[s..e]))
        if (kind == 0) {
            var speaker = payload
            if (speaker.isNone()) {
                speaker = lastSpoken
            }
            if (piece.size > 0) {
                turns.add(Utterance(speaker, piece))
            }
            if (speaker.isSome()) {
                lastSpoken = speaker
            }
        } else {
            if (piece.size > 0) {
                turns.add(Utterance(payload, piece))
            }
            if (payload.isSome()) {
                lastSpoken = payload
            }
        }
        pos = e
    }
    if (pos < n) {
        let nar = trimSpaces(runesToStringText(rs.toArray()[pos..n]))
        if (nar.size > 0) {
            turns.add(Utterance(None, nar))
        }
    }
    coalesceTurns(turns)
}

func sortRegions(regions: ArrayList<(Int64, Int64, Int64, Option<String>)>): Unit {
    var i = 1
    while (i < regions.size) {
        var j = i
        while (j > 0) {
            let a = regions[j - 1]
            let b = regions[j]
            // 位置升序；同起点 quote(0) 在前
            let keyA = (a[0], if (a[2] == 0) { 0 } else { 1 })
            let keyB = (b[0], if (b[2] == 0) { 0 } else { 1 })
            if (keyA[0] > keyB[0] || (keyA[0] == keyB[0] && keyA[1] > keyB[1])) {
                regions[j - 1] = b
                regions[j] = a
            } else {
                break
            }
            j -= 1
        }
        i += 1
    }
}

// 剔除重叠区域（引号优先）
func dropOverlaps(regions: ArrayList<(Int64, Int64, Int64, Option<String>)>): ArrayList<(Int64, Int64, Int64, Option<String>)> {
    let out = ArrayList<(Int64, Int64, Int64, Option<String>)>()
    var curEnd = -1
    for (r in regions) {
        let (s, e, kind, _) = r
        if (s < curEnd) {
            if (kind == 1) {
                continue // 标签被覆盖 → 丢弃
            }
            // quote 覆盖了前面的 colon → 弹出被覆盖的 colon
            while (out.size > 0 && out[out.size - 1][2] == 1 && out[out.size - 1][1] > s) {
                out.remove(at: out.size - 1)
            }
            if (out.size > 0 && s < out[out.size - 1][1]) {
                continue
            }
        }
        out.add(r)
        if (e > curEnd) {
            curEnd = e
        }
    }
    out
}

// 合并相邻同说话人轮次
func coalesceTurns(turns: ArrayList<Utterance>): ArrayList<Utterance> {
    if (turns.size == 0) {
        return turns
    }
    let merged = ArrayList<Utterance>()
    merged.add(turns[0])
    for (i in 1..turns.size) {
        let t = turns[i]
        let prev = merged[merged.size - 1]
        if (prev.speaker == t.speaker) {
            merged[merged.size - 1] = Utterance(prev.speaker, trimSpaces(prev.text + t.text))
        } else {
            merged.add(t)
        }
    }
    merged
}

// 为一个引号区间判定说话人
func attributeQuote(rs: Array<Rune>, openI: Int64, closeEnd: Int64,
    matcher: RoleMatcher): Option<String> {
    let before = sentenceWindowBefore(rs, openI)
    let after = sentenceWindowAfter(rs, closeEnd)
    // 1. 前向标签「角色：」「角色说，」
    let a1 = matcher.labelBefore(runesToStringText(before), false)
    if (a1.isSome()) {
        return a1
    }
    let a2 = matcher.labelBefore(runesToStringText(before), true)
    if (a2.isSome()) {
        return a2
    }
    // 2. 后向归因「，角色+动词」
    let v = matcher.verbAfter(runesToStringText(after))
    if (v.isSome()) {
        return v
    }
    // 3. 破折号「——角色：」
    let d = matcher.dashLabel(runesToStringText(before))
    if (d.isSome()) {
        return d
    }
    // 4. 代词后向 → 走继承
    // Python: PRONOUN_AFTER.match(after.lstrip("，、。 \t"))
    let afterStr = runesToStringText(after)
    let lstripped = lstripChars(afterStr, "，、。 \t")
    if (matcher.pronounAfter(lstripped)) {
        return None
    }
    return None
}

func lstripChars(s: String, chars: String): String {
    let cs = HashSet<Rune>()
    for (r in chars.toRuneArray()) {
        cs.add(r)
    }
    let rs = s.toRuneArray()
    var i = 0
    while (i < rs.size && cs.contains(rs[i])) {
        i += 1
    }
    if (i >= rs.size) {
        return ""
    }
    runesToStringText(rs.toArray()[i..rs.size])
}
