package ppc_text

/*
 * 引号级标注支撑（M3 / T3.3）：标记渲染/剥离、指纹、旁白吸收。
 *
 * 对齐 Python: src/text/annotate.py。
 */

import std.collection.ArrayList
import stdx.crypto.digest.SHA256
import stdx.encoding.base64.toBase64String

// ============================ 引号区间 ============================

// 引号对（annotate.py 的表）
let AN_QUOTE_OPEN = r'“'
let AN_QUOTE_CLOSE = r'”'

// 全部引号区间（与 speaker_turns 的 findQuoteSpansText 同一算法）
public func quoteSpans(text: String): ArrayList<(Int64, Int64)> {
    findQuoteSpansText(text.toRuneArray())
}

// ============================ 轮次装配 ============================

// 按逐段说话人标注构造轮次（相邻同说话人合并）
public func turnsFromSpeakers(text: String, speakers: ArrayList<Option<String>>): ArrayList<Utterance> {
    let rs = text.toRuneArray()
    let n = rs.size
    let turns = ArrayList<Utterance>()
    if (n == 0 || speakers.size == 0) {
        if (trimSpaces(text).size > 0) {
            turns.add(Utterance(None, trimSpaces(text)))
        }
        return turns
    }
    // 均分：Python 侧按 len(text)/len(speakers) 均匀切块
    let segLen = n / Int64(speakers.size)
    var pos = 0
    var i = 0
    while (i < speakers.size) {
        var end = if (i + 1 < speakers.size) { segLen * Int64(i + 1) } else { n }
        if (end > n) {
            end = n
        }
        if (pos < end) {
            let piece = trimSpaces(runesToStringText(rs.toArray()[pos..end]))
            if (piece.size > 0) {
                turns.add(Utterance(speakers[i], piece))
            }
        }
        pos = end
        i += 1
    }
    coalesceTurns(turns)
}

// ============================ 标记渲染 ============================

// [voice:名字] 标记正则（手工扫描）
func findMarkerSpans(text: String): ArrayList<(Int64, Int64, String)> {
    let out = ArrayList<(Int64, Int64, String)>()
    let rs = text.toRuneArray()
    let n = rs.size
    var i = 0
    while (i < n) {
        if (rs[i] == r'[' && i + 1 < n && rs[i + 1] == r'v') {
            // 找 "oice:" 余下前缀（rs[i+1] 已确认是 'v'）
            let prefix = "oice:".toRuneArray()
            var ok = true
            var j = i + 2
            for (p in prefix) {
                if (j >= n || rs[j] != p) {
                    ok = false
                    break
                }
                j += 1
            }
            if (ok) {
                var k = j
                while (k < n && rs[k] != r']') {
                    k += 1
                }
                if (k < n) {
                    let name = runesToStringText(rs.toArray()[j..k])
                    out.add((Int64(i), Int64(k + 1), name))
                    i = k + 1
                    continue
                }
            }
        }
        i += 1
    }
    out
}

func markerSafeName(raw: String): String {
    // 对齐 Python _marker_safe_name: "]"→"】"、换行→空格、strip、空则"旁白"
    var sb = StringBuilder()
    for (r in raw.toRuneArray()) {
        if (r == r']') {
            sb.append(ru2("】"))
        } else if (r == r'\n' || r == r'\r') {
            sb.append(r' ')
        } else {
            sb.append(r)
        }
    }
    let out = trimSpaces(sb.toString())
    if (out.size == 0) {
        return "旁白"
    }
    out
}

// 单字符 Rune 构造（避开与库内 ru() 重名）
func ru2(s: String): Rune {
    let rs = s.toRuneArray()
    rs[0]
}

// 渲染 [voice:名字] 标记（policy: all | changes | none）
// 对齐 Python render_markers：speakers 数量必须等于引号区间数，
// 标记插在引号区间前；policy="changes" 只在说话人变化时插入。
public func renderMarkers(text: String, speakers: ArrayList<Option<String>>,
    policy!: String = "all"): String {
    if (policy == "none" || speakers.size == 0) {
        return text
    }
    let spans = quoteSpans(text)
    if (spans.size != speakers.size) {
        throw IllegalArgumentException("引号数与标注数不一致，无法渲染标记")
    }
    let rs = text.toRuneArray()
    var sb = StringBuilder()
    var cursor = 0
    var prev: Option<String> = None
    for (i in 0..spans.size) {
        let (s, e) = spans[i]
        let name = match (speakers[i]) {
            case Some(sp) => markerSafeName(sp)
            case None => "旁白"
        }
        if (cursor < s) {
            sb.append(runesToStringText(rs.toArray()[cursor..s]))
        }
        let changed = match (prev) {
            case Some(p) => p != name
            case None => true
        }
        if (policy == "all" || changed) {
            sb.append("[voice:")
            sb.append(name)
            sb.append("]")
        }
        sb.append(runesToStringText(rs.toArray()[s..e]))
        prev = Some(name)
        cursor = e
    }
    if (cursor < rs.size) {
        sb.append(runesToStringText(rs.toArray()[cursor..rs.size]))
    }
    sb.toString()
}

// 剥离全部 [voice:...] 标记
public func stripMarkers(text: String): String {
    let spans = findMarkerSpans(text)
    if (spans.size == 0) {
        return text
    }
    let rs = text.toRuneArray()
    var out = StringBuilder()
    var pos = 0
    for ((s, e, _) in spans) {
        out.append(runesToStringText(rs.toArray()[pos..s]))
        pos = e
    }
    out.append(runesToStringText(rs.toArray()[pos..rs.size]))
    out.toString()
}

// ============================ 指纹 ============================

// 文本指纹：SHA-256 前 16 字节的 Base64（缓存键）
public func textFingerprint(text: String): String {
    let sha = SHA256()
    sha.write(text.toArray())
    let digest = sha.finish()
    var head = Array<Byte>(16, { _: Int64 => 0u8 })
    for (i in 0..16) {
        head[i] = digest[i]
    }
    toBase64String(head)
}

// ============================ 旁白吸收 ============================

/*
 * 吸收「不可朗读」内容（纯标点、数字编号等）到相邻旁白。
 * 对齐 Python annotate.py::_absorb_unspeakable 的保守子集。
 */
public func absorbUnspeakable(turns: ArrayList<Utterance>): ArrayList<Utterance> {
    let out = ArrayList<Utterance>()
    for (t in turns) {
        var speakable = false
        for (r in t.text.toRuneArray()) {
            if (isHanziRune(r) || isAsciiAlnumRune(r)) {
                speakable = true
                break
            }
        }
        if (speakable) {
            out.add(t)
        } else if (out.size > 0) {
            let prev = out[out.size - 1]
            out[out.size - 1] = Utterance(prev.speaker, trimSpaces(prev.text + t.text))
        }
    }
    out
}

// ============================ 归因剥离 ============================

/*
 * 剥离引号后的归因描述（，李明笑道：→ 删除）。
 * 对齐 Python annotate.py::strip_attribution 的主路径。
 */
public func stripAttribution(text: String): String {
    let rs = text.toRuneArray()
    let n = rs.size
    let spans = findQuoteSpansText(rs)
    if (spans.size == 0) {
        return text
    }
    var sb = StringBuilder()
    var cursor = 0
    for ((_, e) in spans) {
        sb.append(runesToStringText(rs.toArray()[cursor..e]))
        // 检查紧随其后是否为「，/。 + 短归因 + 说话动词 + ：/，」
        var k = e
        while (k < n && (rs[k] == r'，' || rs[k] == r'。' || rs[k] == r' ')) {
            k += 1
        }
        let nameStart = k
        while (k < n && isHanziRune(rs[k]) && k - nameStart < 8) {
            k += 1
        }
        if (k > nameStart) {
            // 后跟说话动词则视为归因，跳过
            for (v in SPEECH_VERBS) {
                let vrs = v.toRuneArray()
                if (k + vrs.size <= n) {
                    var m = true
                    for (i in 0..vrs.size) {
                        if (rs[k + i] != vrs[i]) {
                            m = false
                            break
                        }
                    }
                    if (m) {
                        var end = k + vrs.size
                        if (end < n && (rs[end] == r'：' || rs[end] == r':' || rs[end] == r'，' || rs[end] == r',')) {
                            end += 1
                        }
                        // 跳过 nameStart..end
                        cursor = end
                        k = end
                        break
                    }
                }
            }
        }
        if (cursor < e) {
            cursor = e
        }
        // cursor 更新为处理过归因后的位置
        if (k > cursor) {
            cursor = k
        }
    }
    if (cursor < n) {
        sb.append(runesToStringText(rs.toArray()[cursor..n]))
    }
    sb.toString()
}
