package ppc_text

/*
 * 多角色配音 cast.yml 角色表（M3 / T3.2）。
 *
 * 对齐 Python: src/text/cast.py。
 *  - roles: 角色名 → 音色（或 {voice, rate, pitch, volume} 韵律偏移）
 *  - narrator / default 兜底；aliases 供 AI 标注
 *  - YAML 解析由 ppc_yaml 完成（调用方读文件后传 YamlValue，保持 ppc_text → ppc_core 依赖）
 */

import std.collection.ArrayList
import std.collection.HashMap
import ppc_core.ConfigException
import ppc_yaml.YamlValue
import ppc_yaml.mapGet

// 角色韵律偏移
public struct VoiceProfile {
    public let rate: Option<String>
    public let pitch: Option<String>
    public let volume: Option<String>

    init(rate!: Option<String> = None, pitch!: Option<String> = None,
        volume!: Option<String> = None) {
        this.rate = rate
        this.pitch = pitch
        this.volume = volume
    }

    public func isEmpty(): Bool {
        this.rate.isNone() && this.pitch.isNone() && this.volume.isNone()
    }
}

public class Cast {
    public let roles: HashMap<String, String> // 角色名 → 音色
    public let narrator: Option<String>
    public let defaultVoice: Option<String>
    public let source: Option<String>
    public let profiles: HashMap<String, VoiceProfile> // 角色名 / __narrator__ / __default__
    public let aliases: HashMap<String, ArrayList<String>>

    init(roles: HashMap<String, String>, narrator: Option<String>, defaultVoice: Option<String>,
        source: Option<String>, profiles: HashMap<String, VoiceProfile>,
        aliases: HashMap<String, ArrayList<String>>) {
        this.roles = roles
        this.narrator = narrator
        this.defaultVoice = defaultVoice
        this.source = source
        this.profiles = profiles
        this.aliases = aliases
    }

    public init() {
        this(HashMap<String, String>(), None, None, None,
            HashMap<String, VoiceProfile>(), HashMap<String, ArrayList<String>>())
    }

    public func hasRoles(): Bool {
        this.roles.size > 0
    }

    // AI 标注用的「规范名 → 别名」表
    public func roleTable(): HashMap<String, ArrayList<String>> {
        let out = HashMap<String, ArrayList<String>>()
        for ((name, _) in this.roles) {
            match (this.aliases.get(name)) {
                case Some(list) => out.add(name, list)
                case None => out.add(name, ArrayList<String>())
            }
        }
        out
    }

    public func roleNames(): ArrayList<String> {
        let out = ArrayList<String>()
        for ((name, _) in this.roles) {
            out.add(name)
        }
        out
    }

    // 说话人 → (音色, 韵律偏移)
    public func profileFor(speaker: Option<String>, fallbackVoice: String): (String, VoiceProfile) {
        var isNarrator = false
        match (speaker) {
            case None => isNarrator = true
            case Some(s) =>
                if (s == "旁白" || s == "narrator" || s == "Narrator") {
                    isNarrator = true
                }
        }
        if (isNarrator) {
            let voice = match (this.narrator) {
                case Some(v) => v
                case None =>
                    match (this.defaultVoice) {
                        case Some(v) => v
                        case None => fallbackVoice
                    }
            }
            var profile = match (this.profiles.get("__narrator__")) {
                case Some(p) => p
                case None => VoiceProfile()
            }
            if (profile.isEmpty() && this.narrator.isNone()) {
                match (this.profiles.get("__default__")) {
                    case Some(p) => profile = p
                    case None => ()
                }
            }
            return (voice, profile)
        }
        let sp = speaker.getOrThrow()
        var profile = match (this.profiles.get(sp)) {
            case Some(p) => p
            case None => VoiceProfile()
        }
        let voice = match (this.roles.get(sp)) {
            case Some(v) => v
            case None =>
                if (profile.isEmpty()) {
                    match (this.profiles.get("__default__")) {
                        case Some(p) => profile = p
                        case None => ()
                    }
                }
                match (this.defaultVoice) {
                    case Some(v) => v
                    case None =>
                        match (this.narrator) {
                            case Some(v) => v
                            case None => fallbackVoice
                        }
                }
        }
        return (voice, profile)
    }

    // 判定分段文本中最先命中的角色
    public func detectSpeaker(text: String): Option<String> {
        if (text.size == 0 || this.roles.size == 0) {
            return None
        }
        var bestPos = -1
        var bestRole: Option<String> = None
        for ((role, _) in this.roles) {
            let pos = this.matchPos(text, role)
            if (pos.isNone()) {
                continue
            }
            let p = pos.getOrThrow()
            if (bestPos < 0 || p < bestPos) {
                bestPos = p
                bestRole = Some(role)
            }
        }
        bestRole
    }

    // 角色在文本中的最佳命中位置
    func matchPos(text: String, role: String): Option<Int64> {
        let rs = text.toRuneArray()
        // 模式 1：行首角色 + 冒号（最强信号）
        var pos = matchLineStartColon(rs, role)
        if (pos.isSome()) {
            return pos
        }
        // 模式 2：角色 + (着|了)? + 说话动词（cast.py 的 _SPEECH_VERBS）
        pos = matchRoleVerb(rs, role)
        if (pos.isSome()) {
            return pos
        }
        // 模式 3：角色名 + 冒号（任意位置）
        pos = matchRoleColonAnywhere(rs, role)
        pos
    }

    // 分段文本 → 音色
    public func voiceFor(text: String, fallback: String): String {
        let role = this.detectSpeaker(text)
        match (role) {
            case None =>
                match (this.narrator) {
                    case Some(v) => v
                    case None =>
                        match (this.defaultVoice) {
                            case Some(v) => v
                            case None => fallback
                        }
                }
            case Some(r) =>
                match (this.roles.get(r)) {
                    case Some(v) => v
                    case None =>
                        match (this.defaultVoice) {
                            case Some(v) => v
                            case None =>
                                match (this.narrator) {
                                    case Some(v) => v
                                    case None => fallback
                                }
                        }
                }
        }
    }

    // 轮次级切分（多角色配音主路径）
    public func splitTurns(text: String): ArrayList<Utterance> {
        splitSpeakerTurns(text, this.roleNames())
    }

    public func summarySource(): String {
        match (this.source) {
            case Some(s) => s
            case None => "<none>"
        }
    }

    // ================================ 解析 ================================

    // 直接从部件构建（LLM 分配结果落 Cast 用）
    public static func fromPartsDirect(roles: HashMap<String, String>, narrator: Option<String>,
        defaultVoice: Option<String>): Cast {
        Cast(roles, narrator, defaultVoice, Some("llm-assign"),
            HashMap<String, VoiceProfile>(), HashMap<String, ArrayList<String>>())
    }

    // 从 ppc_yaml 解析结果构建（调用方负责读文件）
    public static func fromYaml(root: YamlValue, source!: Option<String> = None): Cast {
        let where_ = match (source) {
            case Some(s) => s
            case None => "<dict>"
        }
        let roles = HashMap<String, String>()
        let profiles = HashMap<String, VoiceProfile>()
        match (mapGet(root, "roles")) {
            case Some(YMap(pairs)) =>
                for ((name, value) in pairs) {
                    let nm = trimSpaces(name)
                    if (nm.size == 0) {
                        continue
                    }
                    let (voice, profile) = parseOne(value, "roles.${nm}", where_)
                    if (voice.size == 0) {
                        continue
                    }
                    roles.add(nm, voice)
                    if (!profile.isEmpty()) {
                        profiles.add(nm, profile)
                    }
                }
            case _ => ()
        }
        let aliases = HashMap<String, ArrayList<String>>()
        match (mapGet(root, "aliases")) {
            case Some(YMap(pairs)) =>
                for ((name, value) in pairs) {
                    let nm = trimSpaces(name)
                    if (nm.size == 0) {
                        continue
                    }
                    let items = ArrayList<String>()
                    match (value) {
                        case YStr(v) => items.add(v)
                        case YSeq(vs) =>
                            for (v in vs) {
                                match (v) {
                                    case YStr(sv) => items.add(sv)
                                    case _ => ()
                                }
                            }
                        case _ => throw ConfigException("cast.aliases.${nm} 应为字符串或列表: ${where_}")
                    }
                    let cleaned = ArrayList<String>()
                    for (i in items) {
                        let t = trimSpaces(i)
                        if (t.size > 0) {
                            cleaned.add(t)
                        }
                    }
                    if (cleaned.size > 0) {
                        aliases.add(nm, cleaned)
                    }
                }
            case _ => ()
        }
        let (narrator, narratorProfile) = parseOneOptional(mapGet(root, "narrator"), "narrator", where_)
        let (defaultV, defaultProfile) = parseOneOptional(mapGet(root, "default"), "default", where_)
        if (!narratorProfile.isEmpty()) {
            profiles.add("__narrator__", narratorProfile)
        }
        if (!defaultProfile.isEmpty()) {
            profiles.add("__default__", defaultProfile)
        }
        return Cast(roles, narrator, defaultV, source, profiles, aliases)
    }
}

// 解析单个角色配置：音色串或 {voice, rate, pitch, volume}
func parseOne(value: YamlValue, label: String, where_: String): (String, VoiceProfile) {
    match (value) {
        case YStr(text) => return (trimSpaces(text), VoiceProfile())
        case YMap(_) => ()
        case _ => throw ConfigException("${label} 应为音色字符串或 {voice, rate, pitch, volume} 映射: ${where_}")
    }
    let m = value
    var voice = ""
    match (mapGet(m, "voice")) {
        case Some(YStr(v)) => voice = trimSpaces(v)
        case _ => ()
    }
    if (voice.size == 0) {
        throw ConfigException("${label} 缺少 voice 字段: ${where_}")
    }
    var rate: Option<String> = None
    var pitch: Option<String> = None
    var volume: Option<String> = None
    match (mapGet(m, "rate")) {
        case Some(YStr(v)) =>
            let t = trimSpaces(v)
            if (t.size > 0) {
                rate = Some(normalizeRate(t))
            }
        case _ => ()
    }
    match (mapGet(m, "pitch")) {
        case Some(YStr(v)) =>
            let t = trimSpaces(v)
            if (t.size > 0) {
                pitch = Some(normalizePitch(t))
            }
        case _ => ()
    }
    match (mapGet(m, "volume")) {
        case Some(YStr(v)) =>
            let t = trimSpaces(v)
            if (t.size > 0) {
                volume = Some(normalizeVolume(t))
            }
        case _ => ()
    }
    (voice, VoiceProfile(rate: rate, pitch: pitch, volume: volume))
}

func parseOneOptional(value: Option<YamlValue>, label: String,
    where_: String): (Option<String>, VoiceProfile) {
    match (value) {
        case None => (None, VoiceProfile())
        case Some(v) =>
            let (voice, profile) = parseOne(v, label, where_)
            if (voice.size == 0) {
                return (None, VoiceProfile())
            }
            return (Some(voice), profile)
    }
}

// 行首角色 + 冒号（cast.py _PREFIX_RE：^\s*["'""''（(]?\s*([一-龥]{1,8})\s*[:：]）
func matchLineStartColon(rs: Array<Rune>, role: String): Option<Int64> {
    var i = 0
    let n = rs.size
    while (i < n && isSpaceRune(rs[i])) {
        i += 1
    }
    if (i < n) {
        let c = rs[i]
        if (c == r'"' || c == r'\'' || c == r'“' || c == r'”' || c == r'‘' || c == r'’' ||
            c == r'（' || c == r'(') {
            i += 1
        }
    }
    while (i < n && isSpaceRune(rs[i])) {
        i += 1
    }
    // 连续 1-8 汉字 + 可选空白 + 冒号
    let nameStart = i
    var j = i
    while (j < n && isHanziRune(rs[j]) && j - nameStart < 8) {
        j += 1
    }
    if (j == nameStart) {
        return None
    }
    var k = j
    while (k < n && isSpaceRune(rs[k])) {
        k += 1
    }
    if (k >= n || !(rs[k] == r':' || rs[k] == r'：')) {
        return None
    }
    let name = runesToStringText(rs.toArray()[nameStart..j])
    // 组 1 == role 或 endswith(role)
    if (name == role || name.endsWith(role)) {
        return Some(0) // m.start() = 0
    }
    None
}

let CAST_SPEECH_VERBS: ArrayList<String> = buildCastSpeechVerbs()

func buildCastSpeechVerbs(): ArrayList<String> {
    let l = ArrayList<String>()
    for (v in ["说道", "说", "道", "喊", "叫", "问", "答", "吼", "嚷", "咆哮", "嘟囔", "呢喃",
        "喃喃", "低语", "叹息", "叹道", "笑道", "哭道", "骂", "喝道", "嚷道", "应道",
        "附和", "打断", "解释", "回答", "反问", "质问", "冷冷道", "淡淡道", "沉声"]) {
        l.add(v)
    }
    l
}

// 角色 + (着|了)? + 说话动词
func matchRoleVerb(rs: Array<Rune>, role: String): Option<Int64> {
    let rr = role.toRuneArray()
    let n = rs.size
    var i = 0
    while (i + rr.size <= n) {
        var ok = true
        for (k in 0..rr.size) {
            if (rs[i + k] != rr[k]) {
                ok = false
                break
            }
        }
        if (ok) {
            var p = i + rr.size
            if (p < n && (rs[p] == r'着' || rs[p] == r'了')) {
                p += 1
            }
            for (v in CAST_SPEECH_VERBS) {
                let vrs = v.toRuneArray()
                if (p + vrs.size > n) {
                    continue
                }
                var vm = true
                for (k in 0..vrs.size) {
                    if (rs[p + k] != vrs[k]) {
                        vm = false
                        break
                    }
                }
                if (vm) {
                    return Some(Int64(i))
                }
            }
        }
        i += 1
    }
    None
}

// 角色名 + 可选空白 + 冒号（任意位置）
func matchRoleColonAnywhere(rs: Array<Rune>, role: String): Option<Int64> {
    let rr = role.toRuneArray()
    let n = rs.size
    var i = 0
    while (i + rr.size <= n) {
        var ok = true
        for (k in 0..rr.size) {
            if (rs[i + k] != rr[k]) {
                ok = false
                break
            }
        }
        if (ok) {
            var k = i + rr.size
            while (k < n && isSpaceRune(rs[k])) {
                k += 1
            }
            if (k < n && (rs[k] == r':' || rs[k] == r'：')) {
                return Some(Int64(i))
            }
        }
        i += 1
    }
    None
}
