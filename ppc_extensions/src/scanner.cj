package ppc_extensions

/*
 * 扩展安全扫描（M5 / T5.1b）。
 *
 * 对齐 Python: src/extensions/scanner.py + security_scan.py。
 * Python 侧用 ast 模块做 AST 级扫描；仓颉宿主无 Python 解析器，
 * 采用「正则/行扫描 + 导入别名还原」的等价实现（fallback 原则：
 * 规则集合、严重度、权限抑制、STRICT 阻断语义与 Python 完全对齐）。
 *
 *  - SecuritySeverity / SecurityIssue / SecurityScanResult
 *  - ExtensionSecurityScanner：危险导入/函数调用/子进程/网络/文件写/
 *    硬编码密钥/yaml.load/getattr 动态取函数
 *  - SecurityScanCoordinator：mtime/size 缓存 + 权限抑制 + 级别策略
 *  - extractDeclaredPermissions：manifest 优先，回退 extension.py 正则
 */

import std.collection.ArrayList
import std.collection.HashMap
import std.fs.File
import std.fs.FileInfo
import std.fs.Directory
import std.fs.exists
import std.regex.Regex
import std.regex.RegexFlag

// ============================ 数据模型 ============================

public enum SecuritySeverity {
    | Low
    | Medium
    | High
    | Critical

    public func code(): String {
        match (this) {
            case Low => "low"
            case Medium => "medium"
            case High => "high"
            case Critical => "critical"
        }
    }

    public func weight(): Int64 {
        match (this) {
            case Low => 1
            case Medium => 5
            case High => 20
            case Critical => 50
        }
    }
}

public class SecurityIssue {
    public let severity: SecuritySeverity
    public let ruleId: String
    public let message: String
    public let location: String
    public let suggestion: String

    public init(severity: SecuritySeverity, ruleId: String, message: String, location: String,
        suggestion: String) {
        this.severity = severity
        this.ruleId = ruleId
        this.message = message
        this.location = location
        this.suggestion = suggestion
    }
}

public class SecurityScanResult {
    public let filePath: String
    public var issues = ArrayList<SecurityIssue>()
    public var riskScore: Int64 = 0
    // (severity, count)
    public var summary = ArrayList<(String, Int64)>()
    // 所需权限（大写，如 NETWORK / SUBPROCESS / FILESYSTEM_WRITE）
    public var requiredPermissions = ArrayList<String>()

    public init(filePath: String) {
        this.filePath = filePath
    }

    public func calculateRiskScore(): Unit {
        riskScore = 0
        summary = ArrayList<(String, Int64)>()
        summary.add(("critical", 0))
        summary.add(("high", 0))
        summary.add(("medium", 0))
        summary.add(("low", 0))
        for (issue in issues) {
            riskScore += issue.severity.weight()
            bumpSummary(issue.severity.code())
        }
    }

    func bumpSummary(sev: String): Unit {
        for (i in 0..summary.size) {
            if (summary[i][0] == sev) {
                summary[i] = (sev, summary[i][1] + 1)
                return
            }
        }
        summary.add((sev, 1))
    }

    public func summaryGet(sev: String): Int64 {
        for ((k, v) in summary) {
            if (k == sev) {
                return v
            }
        }
        return 0
    }

    public func hasCriticalOrHigh(): Bool {
        for (issue in issues) {
            match (issue.severity) {
                case Critical => return true
                case High => return true
                case _ => ()
            }
        }
        return false
    }

    // 根据已声明权限抑制对应 issue（required_permissions 不变）
    public func filterByDeclaredPermissions(declared: ArrayList<String>): Unit {
        if (declared.isEmpty()) {
            return
        }
        let kept = ArrayList<SecurityIssue>()
        for (issue in issues) {
            match (ruleToPermission(issue.ruleId)) {
                case Some(p) =>
                    if (!declared.contains(p)) {
                        kept.add(issue)
                    }
                case None => kept.add(issue)
            }
        }
        issues = kept
        calculateRiskScore()
    }

    public func requiredPermissionsHas(p: String): Bool {
        return requiredPermissions.contains(p)
    }

    // JSON 摘要（对齐 Python to_dict）
    public func toJson(): String {
        let sb = StringBuilder()
        sb.append("{\"file_path\":\"${auditJsonEscape(filePath)}\"")
        sb.append(",\"risk_score\":${riskScore}")
        sb.append(",\"summary\":{")
        var first = true
        for ((k, v) in summary) {
            if (!first) {
                sb.append(",")
            }
            first = false
            sb.append("\"${k}\":${v}")
        }
        sb.append("}")
        sb.append(",\"required_permissions\":[")
        first = true
        for (p in requiredPermissions) {
            if (!first) {
                sb.append(",")
            }
            first = false
            sb.append("\"${p}\"")
        }
        sb.append("]")
        sb.append(",\"issues\":[")
        first = true
        for (i in issues) {
            if (!first) {
                sb.append(",")
            }
            first = false
            sb.append("{\"severity\":\"${i.severity.code()}\"")
            sb.append(",\"rule_id\":\"${auditJsonEscape(i.ruleId)}\"")
            sb.append(",\"message\":\"${auditJsonEscape(i.message)}\"")
            sb.append(",\"location\":\"${auditJsonEscape(i.location)}\"")
            sb.append(",\"suggestion\":\"${auditJsonEscape(i.suggestion)}\"}")
        }
        sb.append("]}")
        return sb.toString()
    }
}

// ============================ 规则表 ============================

struct ImportRule {
    let severity: SecuritySeverity
    let ruleId: String
    let message: String
    public init(severity: SecuritySeverity, ruleId: String, message: String) {
        this.severity = severity
        this.ruleId = ruleId
        this.message = message
    }
}

struct FuncRule {
    let severity: SecuritySeverity
    let ruleId: String
    let message: String
    public init(severity: SecuritySeverity, ruleId: String, message: String) {
        this.severity = severity
        this.ruleId = ruleId
        this.message = message
    }
}

func dangerousImportRules(): ArrayList<(String, ImportRule)> {
    let out = ArrayList<(String, ImportRule)>()
    out.add(("pickle", ImportRule(Critical, "DANGEROUS_IMPORT_PICKLE", "导入 pickle 模块可能导致反序列化漏洞")))
    out.add(("subprocess", ImportRule(Medium, "IMPORT_SUBPROCESS", "导入 subprocess 模块，标记为需要 SUBPROCESS 权限")))
    out.add(("ctypes", ImportRule(High, "DANGEROUS_IMPORT", "ctypes can load shared libraries and execute arbitrary code")))
    out.add(("socket", ImportRule(Medium, "DANGEROUS_IMPORT", "socket provides raw network access")))
    out.add(("code", ImportRule(High, "DANGEROUS_IMPORT", "code module enables interactive interpreter")))
    out.add(("pty", ImportRule(High, "DANGEROUS_IMPORT", "pty can spawn terminal processes")))
    out.add(("importlib", ImportRule(Medium, "DANGEROUS_IMPORT", "importlib enables dynamic module loading")))
    return out
}

func dangerousFuncRules(): ArrayList<(String, FuncRule)> {
    let out = ArrayList<(String, FuncRule)>()
    out.add(("pickle.loads", FuncRule(Critical, "PICKLE_LOADS", "调用 pickle.loads() 可能导致任意代码执行")))
    out.add(("pickle.load", FuncRule(Critical, "PICKLE_LOAD", "调用 pickle.load() 可能导致任意代码执行")))
    out.add(("os.system", FuncRule(High, "OS_SYSTEM", "调用 os.system() 存在命令注入风险")))
    out.add(("os.popen", FuncRule(High, "OS_POPEN", "调用 os.popen() 存在命令注入风险")))
    out.add(("eval", FuncRule(Critical, "EVAL", "调用 eval() 可能导致任意代码执行")))
    out.add(("exec", FuncRule(Critical, "EXEC", "调用 exec() 可能导致任意代码执行")))
    out.add(("__import__", FuncRule(High, "DYNAMIC_IMPORT", "使用 __import__() 动态导入模块")))
    out.add(("marshal.loads", FuncRule(Critical, "MARSHAL_LOADS", "调用 marshal.loads() 可能导致任意代码执行")))
    out.add(("os.remove", FuncRule(Medium, "FILE_DELETE", "os.remove deletes files")))
    out.add(("os.unlink", FuncRule(Medium, "FILE_DELETE", "os.unlink deletes files")))
    out.add(("shutil.rmtree", FuncRule(High, "DIRECTORY_DELETE", "shutil.rmtree deletes directory trees")))
    out.add(("os.execv", FuncRule(High, "PROCESS_REPLACE", "os.execv replaces current process")))
    out.add(("os.execve", FuncRule(High, "PROCESS_REPLACE", "os.execve replaces current process")))
    out.add(("os.execvp", FuncRule(High, "PROCESS_REPLACE", "os.execvp replaces current process")))
    out.add(("os.execvpe", FuncRule(High, "PROCESS_REPLACE", "os.execvpe replaces current process")))
    out.add(("pty.spawn", FuncRule(High, "SUBPROCESS_SPAWN", "pty.spawn spawns terminal processes")))
    out.add(("code.interact", FuncRule(High, "INTERACTIVE_EXEC", "code.interact starts interactive interpreter")))
    out.add(("importlib.import_module", FuncRule(Medium, "DYNAMIC_IMPORT", "importlib.import_module dynamically loads modules")))
    return out
}

let NETWORK_MODULES = ["requests", "urllib", "urllib3", "aiohttp", "httpx", "socket"]

func networkFunctions(): ArrayList<String> {
    let out = ArrayList<String>()
    out.add("requests.get")
    out.add("requests.post")
    out.add("requests.put")
    out.add("requests.delete")
    out.add("requests.patch")
    out.add("requests.head")
    out.add("aiohttp.ClientSession.get")
    out.add("aiohttp.ClientSession.post")
    return out
}

let SUBPROCESS_EXEC_FUNCS = ["call", "Popen", "run", "check_output", "check_call", "getoutput"]

let FILE_WRITE_MODES = ["w", "a", "wb", "ab", "w+", "a+", "wb+", "ab+", "x", "xb", "xt", "x+", "xb+", "w+b"]

// rule_id → 权限值（可被声明抑制；pickle/eval/exec/shell=True 不在此列）
func rulePermissionTable(): ArrayList<(String, String)> {
    let out = ArrayList<(String, String)>()
    out.add(("IMPORT_SUBPROCESS", "subprocess"))
    out.add(("SUBPROCESS_CALL", "subprocess"))
    out.add(("NETWORK_MODULE_DETECTED", "network"))
    out.add(("NETWORK_REQUEST", "network"))
    out.add(("FILE_WRITE", "filesystem_write"))
    out.add(("FILE_DELETE", "filesystem_delete"))
    out.add(("DIRECTORY_DELETE", "filesystem_delete"))
    return out
}

func ruleToPermission(ruleId: String): ?String {
    for ((r, p) in rulePermissionTable()) {
        if (r == ruleId) {
            return Some(p)
        }
    }
    return None
}

func suggestionFor(funcName: String): String {
    match (funcName) {
        case "pickle.loads" => return "避免使用 pickle.loads() 反序列化不可信数据，改用 JSON 等安全格式"
        case "pickle.load" => return "避免使用 pickle.load() 反序列化不可信数据，改用 JSON 等安全格式"
        case "os.system" => return "避免使用 os.system()，改用 subprocess.run() 并设置 shell=False"
        case "os.popen" => return "避免使用 os.popen()，改用 subprocess.Popen() 并设置 shell=False"
        case "eval" => return "禁止使用 eval()，改用 ast.literal_eval() 或其他安全的解析方式"
        case "exec" => return "禁止使用 exec()，重构代码避免动态执行"
        case "__import__" => return "避免使用 __import__()，使用常规 import 语句"
        case "marshal.loads" => return "避免使用 marshal.loads() 反序列化不可信数据"
        case _ => return "请审查该函数调用的安全性"
    }
}

// ============================ 扫描器 ============================

let SECRET_RE = Regex("(?i)(api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|app[_-]?secret|private[_-]?key|password|passwd|pwd)\\b\\s*['\"]?\\s*[:=]\\s*['\"]([^'\"\\s]{6,})['\"]", [RegexFlag.Unicode])
let IMPORT_RE = Regex("^\\s*import\\s+([A-Za-z_][A-Za-z0-9_.]*)\\s*(?:as\\s+([A-Za-z_][A-Za-z0-9_]*))?", [])
let FROM_IMPORT_RE = Regex("^\\s*from\\s+([A-Za-z_][A-Za-z0-9_.]*)\\s+import\\s+(.+)$", [])
let IMPORT_AS_RE = Regex("([A-Za-z_][A-Za-z0-9_]*)\\s*(?:as\\s+([A-Za-z_][A-Za-z0-9_]*))?", [])
let GETATTR_RE = Regex("getattr\\s*\\(\\s*([A-Za-z_][A-Za-z0-9_.]*)\\s*,\\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]", [RegexFlag.Unicode])
let OPEN_WRITE_RE = Regex("open\\s*\\([^)]*,\\s*['\"]([wax][+b]?)['\"]", [RegexFlag.Unicode])
let IDENT_CALL_RE = Regex("([A-Za-z_][A-Za-z0-9_.]*)\\s*\\(", [])

public class ExtensionSecurityScanner {
    public init() {}

    // 扫描单个 Python 源文件
    public func scanFile(filePath: String): SecurityScanResult {
        let result = SecurityScanResult(filePath)
        var source = ""
        try {
            source = String.fromUtf8(File.readFrom(filePath))
        } catch (_: Exception) {
            return result
        }
        scanSource(source, result, filePath)
        result.calculateRiskScore()
        return result
    }

    // 扫描目录下所有 Python 文件（递归；__init__.py 必扫，其余 _ 前缀跳过）
    public func scanDirectory(dirPath: String): ArrayList<SecurityScanResult> {
        let results = ArrayList<SecurityScanResult>()
        for (py in collectPyFiles(dirPath)) {
            results.add(scanFile(py))
        }
        return results
    }

    func collectPyFiles(dirPath: String): ArrayList<String> {
        let out = ArrayList<String>()
        if (!exists(dirPath)) {
            return out
        }
        // 手动栈式递归（Directory.walk 为非递归）
        let stack = ArrayList<String>()
        stack.add(dirPath)
        while (!stack.isEmpty()) {
            let dir = stack[stack.size - 1]
            stack.remove((stack.size - 1)..stack.size)
            var entries = ArrayList<FileInfo>()
            try {
                for (e in Directory.readFrom(dir)) {
                    entries.add(e)
                }
            } catch (_: Exception) {
                continue
            }
            // 按名插入排序（保证稳定扫描序）
            var si = 1
            while (si < entries.size) {
                var sj = si
                while (sj > 0 && entries[sj - 1].name > entries[sj].name) {
                    let t = entries[sj - 1]
                    entries[sj - 1] = entries[sj]
                    entries[sj] = t
                    sj -= 1
                }
                si += 1
            }
            for (e in entries) {
                if (e.name.startsWith(".")) {
                    continue
                }
                let p = dir + "/" + e.name
                if (e.isDirectory()) {
                    if (e.name == "__pycache__") {
                        continue
                    }
                    stack.add(p)
                } else if (e.name.endsWith(".py")) {
                    // __init__.py 是包加载入口必须扫描；其余 _ 前缀私有模块跳过
                    if (e.name == "__init__.py" || !e.name.startsWith("_")) {
                        out.add(p)
                    }
                }
            }
        }
        return out
    }

    // 扫描源码（正则 + 别名还原）
    public func scanSource(source: String, result: SecurityScanResult, fileDisplay: String): Unit {
        let lines = source.split("\n")
        // 1. 导入别名预扫描（对齐 Python 别名表；防止 `import os as o` 绕过）
        let aliases = HashMap<String, String>()
        for (raw in lines) {
            collectAliases(raw, aliases)
        }
        // 2. 逐行规则匹配
        var lineNo: Int64 = 0
        for (raw in lines) {
            lineNo += 1
            scanLine(raw, lineNo, aliases, result, fileDisplay)
        }
    }

    func collectAliases(line: String, aliases: HashMap<String, String>): Unit {
        let ims = IMPORT_RE.findAll(line, group: true)
        if (ims.size > 0) {
            let m = ims[0]
            if (m.groupCount() >= 1) {
                let dotted = m.matchString(1)
                let asName: ?String = if (m.groupCount() >= 2) { Some(m.matchString(2)) } else { None }
                match (asName) {
                    case Some(a) =>
                        // import X.Y as a -> a 绑定到 X.Y
                        if (!aliases.contains(a)) {
                            aliases.add(a, dotted)
                        }
                    case None =>
                        // import X.Y 只绑定顶层名 X
                        let base = topSegment(dotted)
                        if (!aliases.contains(base)) {
                            aliases.add(base, base)
                        }
                }
            }
        }
        let fms = FROM_IMPORT_RE.findAll(line, group: true)
        if (fms.size > 0) {
            let m = fms[0]
            if (m.groupCount() >= 2) {
                let module = m.matchString(1)
                let namesStr = m.matchString(2)
                for (part in namesStr.split(",")) {
                    let noms = IMPORT_AS_RE.findAll(part.trimAscii(), group: true)
                    if (noms.size > 0) {
                        let nm = noms[0]
                        if (nm.groupCount() >= 1) {
                            let name = nm.matchString(1)
                            let asName: ?String = if (nm.groupCount() >= 2) { Some(nm.matchString(2)) } else { None }
                            if (name != "*" && !name.isEmpty()) {
                                let local = asName ?? name
                                if (!aliases.contains(local)) {
                                    aliases.add(local, "${module}.${name}")
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    func resolveAlias(dotted: String, aliases: HashMap<String, String>): String {
        let head: String
        let rest: String
        match (dotted.indexOf(".")) {
            case Some(i) =>
                head = dotted[0..i]
                rest = dotted[i..dotted.size]
            case None =>
                head = dotted
                rest = ""
        }
        match (aliases.get(head)) {
            case Some(real) => return real + rest
            case None => return dotted
        }
    }

    func scanLine(line: String, lineNo: Int64, aliases: HashMap<String, String>,
        result: SecurityScanResult, fileDisplay: String): Unit {
        let stripped = trimLeadingWhitespace(line)
        if (stripped.startsWith("#")) {
            return
        }
        // # 后为注释（保守截断；字符串内 # 的场景按前半段扫描）
        var codePart = line
        match (line.indexOf("#")) {
            case Some(i) => codePart = line[0..i]
            case None => ()
        }
        let location = "${fileDisplay}:${lineNo}"

        // ---- 导入规则 ----
        scanImports(line, location, result)

        // ---- 硬编码密钥 ----
        let secrets = SECRET_RE.findAll(codePart, group: true)
        for (m in secrets) {
            result.issues.add(SecurityIssue(High, "HARDCODED_SECRET",
                "检测到可能硬编码的敏感信息: ${m.matchString(1)}", location,
                "请将敏感信息迁移到环境变量、配置文件或密钥管理服务中"))
        }

        // ---- getattr 动态取函数 ----
        let getattrs = GETATTR_RE.findAll(codePart, group: true)
        for (m in getattrs) {
            let target = resolveAlias(m.matchString(1), aliases) + "." + m.matchString(2)
            reportDynamicAttribute(target, location, result)
        }

        // ---- 函数调用规则（按标识符扫描 + 别名还原）----
        let calls = IDENT_CALL_RE.findAll(codePart, group: true)
        for (m in calls) {
            let raw = m.matchString(1)
            let funcName = resolveAlias(raw, aliases)
            // 危险函数
            for ((name, rule) in dangerousFuncRules()) {
                if (funcName == name) {
                    result.issues.add(SecurityIssue(rule.severity, rule.ruleId,
                        rule.message, location, suggestionFor(funcName)))
                }
            }
            // subprocess 执行函数
            if (funcName.startsWith("subprocess.")) {
                let tail = lastSeg(funcName)
                if (strArrHas(SUBPROCESS_EXEC_FUNCS, tail)) {
                    addRequiredPermission(result, "SUBPROCESS")
                    if (codePart.contains("shell") && codePart.contains("True")) {
                        result.issues.add(SecurityIssue(Critical, "SUBPROCESS_SHELL_TRUE",
                            "调用 ${funcName} 时使用 shell=True，存在命令注入风险", location,
                            "请使用 shell=False 并以列表形式传递参数，避免命令注入"))
                    } else {
                        result.issues.add(SecurityIssue(Medium, "SUBPROCESS_CALL",
                            "调用 ${funcName} 执行子进程", location,
                            "请确保输入参数经过验证，避免命令注入"))
                    }
                }
            }
            // 网络请求
            if (strListHas(networkFunctions(), funcName) ||
                funcName.startsWith("urllib.") || funcName.startsWith("aiohttp.")) {
                addRequiredPermission(result, "NETWORK")
                result.issues.add(SecurityIssue(Low, "NETWORK_REQUEST",
                    "检测到网络请求: ${funcName}", location,
                    "请确保扩展已声明 NETWORK 权限"))
            }
            // yaml.load 无 Loader
            if (funcName == "yaml.load" || funcName == "yaml.load_all") {
                if (!codePart.contains("Loader")) {
                    result.issues.add(SecurityIssue(High, "UNSAFE_YAML_LOAD",
                        "调用 ${funcName}() 时未指定 Loader 参数，存在反序列化风险", location,
                        "请使用 yaml.safe_load() 或显式指定 Loader=yaml.SafeLoader"))
                }
            }
        }

        // ---- 文件写模式 ----
        let opens = OPEN_WRITE_RE.findAll(codePart, group: true)
        for (m in opens) {
            let mode = m.matchString(1)
            if (strArrHas(FILE_WRITE_MODES, mode)) {
                addRequiredPermission(result, "FILESYSTEM_WRITE")
                result.issues.add(SecurityIssue(Medium, "FILE_WRITE",
                    "检测到文件写入操作: open(..., mode='${mode}')", location,
                    "请确保扩展已声明 FILESYSTEM_WRITE 权限"))
            }
        }
    }

    func scanImports(line: String, location: String, result: SecurityScanResult): Unit {
        // import X / import X.Y
        let ims = IMPORT_RE.findAll(line, group: true)
        if (ims.size > 0 && ims[0].groupCount() >= 1) {
            let module = topSegment(ims[0].matchString(1))
            checkImportModule(module, location, result)
        }
        // from X import ...
        let fms = FROM_IMPORT_RE.findAll(line, group: true)
        if (fms.size > 0 && fms[0].groupCount() >= 2) {
            let module = fms[0].matchString(1)
            let base = topSegment(module)
            checkFromImport(base, module, location, result)
        }
    }

    func checkImportModule(module: String, location: String, result: SecurityScanResult): Unit {
        for ((name, rule) in dangerousImportRules()) {
            if (module == name) {
                result.issues.add(SecurityIssue(rule.severity, rule.ruleId, rule.message,
                    location, "请审查是否真的需要导入 ${module}，并确保安全使用"))
            }
        }
        if (strArrHas(NETWORK_MODULES, module)) {
            addRequiredPermission(result, "NETWORK")
            result.issues.add(SecurityIssue(Low, "NETWORK_MODULE_DETECTED",
                "检测到网络模块导入: ${module}", location,
                "请确保扩展已声明 NETWORK 权限"))
        }
    }

    func checkFromImport(base: String, module: String, location: String, result: SecurityScanResult): Unit {
        if (base == "pickle") {
            result.issues.add(SecurityIssue(High, "DANGEROUS_IMPORT_PICKLE",
                "从 pickle 导入模块可能导致反序列化漏洞", location,
                "请审查是否真的需要使用 pickle"))
        }
        if (strArrHas(NETWORK_MODULES, base)) {
            addRequiredPermission(result, "NETWORK")
            result.issues.add(SecurityIssue(Low, "NETWORK_MODULE_DETECTED",
                "检测到网络模块导入: ${base}", location,
                "请确保扩展已声明 NETWORK 权限"))
        }
        if (base == "subprocess") {
            addRequiredPermission(result, "SUBPROCESS")
            result.issues.add(SecurityIssue(Medium, "IMPORT_SUBPROCESS",
                "导入 subprocess 模块，标记为需要 SUBPROCESS 权限", location,
                "请确保扩展已声明 SUBPROCESS 权限并安全使用"))
        }
    }

    func reportDynamicAttribute(target: String, location: String, result: SecurityScanResult): Unit {
        var normalized = target
        if (normalized.startsWith("builtins.")) {
            normalized = normalized["builtins.".size..normalized.size]
        }
        for ((name, rule) in dangerousFuncRules()) {
            if (normalized == name) {
                result.issues.add(SecurityIssue(rule.severity, "GETATTR_${rule.ruleId}",
                    "通过字符串属性访问获取危险函数: ${rule.message}", location,
                    suggestionFor(normalized)))
                return
            }
        }
        if (normalized.startsWith("subprocess.") && strArrHas(SUBPROCESS_EXEC_FUNCS, lastSeg(normalized))) {
            result.issues.add(SecurityIssue(High, "GETATTR_SUBPROCESS_DYNAMIC_CALL",
                "通过 getattr 动态获取 ${normalized} 执行子进程", location,
                suggestionFor(normalized)))
        }
    }

    func addRequiredPermission(result: SecurityScanResult, perm: String): Unit {
        if (!result.requiredPermissions.contains(perm)) {
            result.requiredPermissions.add(perm)
        }
    }
}

func topSegment(s: String): String {
    match (s.indexOf(".")) {
        case Some(i) => return s[0..i]
        case None => return s
    }
}

func lastSeg(s: String): String {
    match (s.lastIndexOf(".")) {
        case Some(i) => return s[(i + 1)..s.size]
        case None => return s
    }
}

func strArrHas(arr: Array<String>, key: String): Bool {
    for (x in arr) {
        if (x == key) {
            return true
        }
    }
    return false
}

func strListHas(arr: ArrayList<String>, key: String): Bool {
    for (x in arr) {
        if (x == key) {
            return true
        }
    }
    return false
}

func trimLeadingWhitespace(s: String): String {
    var i = 0
    let bytes = s.toArray()
    while (i < bytes.size && (bytes[i] == 0x20 || bytes[i] == 0x09)) {
        i += 1
    }
    return s[i..s.size]
}

// ============================ 已声明权限提取 ============================

// 从 extension.py 正则提取 ExtensionMetadata(...) 中 permissions=[...] 字面量
// （manifest 缺失时的回退；对齐 Python _ast_extract_permissions）
func astExtractPermissions(extFile: String): ArrayList<String> {
    let declared = ArrayList<String>()
    let text: String
    try {
        text = String.fromUtf8(File.readFrom(extFile))
    } catch (_: Exception) {
        return declared
    }
    // 定位 permissions=[...] 块，提取 ExtensionPermission.XXX 成员
    let permsRe = Regex("permissions\\s*=\\s*\\[([^\\]]*)\\]", [RegexFlag.Unicode])
    let attrRe = Regex("ExtensionPermission\\.([A-Z_]+)", [])
    let blocks = permsRe.findAll(text, group: true)
    for (b in blocks) {
        let body = b.matchString(1)
        let attrs = attrRe.findAll(body, group: true)
        for (a in attrs) {
            let perm = toLowerAsciiExt(a.matchString(1))
            if (!declared.contains(perm)) {
                declared.add(perm)
            }
        }
    }
    return declared
}

func toLowerAsciiExt(s: String): String {
    // 局部小写（仅 ASCII）
    let sb = StringBuilder()
    let bytes = s.toArray()
    for (i in 0..bytes.size) {
        var b = bytes[i]
        if (b >= 0x41 && b <= 0x5A) {
            b += 0x20
        }
        sb.append(Rune(UInt32(b)))
    }
    return sb.toString()
}

// 扩展 this 上的小写工具（避免与 ppc_utils 命名冲突）
public func toLowerCaseAsciiExt(s: String): String {
    return toLowerAsciiExt(s)
}

// 提取扩展已声明权限：manifest 优先，回退 extension.py 静态解析
public func extractDeclaredPermissions(extensionDir: String,
    manifest: ?ExtensionManifest): ArrayList<String> {
    match (manifest) {
        case Some(m) =>
            if (!m.permissions.isEmpty()) {
                let out = ArrayList<String>()
                for (p in m.permissions) {
                    out.add(p)
                }
                return out
            }
        case None => ()
    }
    let extFile = extensionDir + "/extension.py"
    if (exists(extFile)) {
        return astExtractPermissions(extFile)
    }
    return ArrayList<String>()
}

// ============================ 扫描协调器 ============================

struct ScanCacheEntry {
    let mtimeMs: Int64
    let size: Int64
    let result: SecurityScanResult
    public init(mtimeMs: Int64, size: Int64, result: SecurityScanResult) {
        this.mtimeMs = mtimeMs
        this.size = size
        this.result = result
    }
}

public class SecurityScanCoordinator {
    private let scanner: ExtensionSecurityScanner
    private let scanCache = HashMap<String, ScanCacheEntry>()
    private let permCache = HashMap<String, (Int64, Int64, ArrayList<String>)>()
    private var lastResultsList = ArrayList<SecurityScanResult>()

    public init(scanner!: ?ExtensionSecurityScanner = None) {
        match (scanner) {
            case Some(s) => this.scanner = s
            case None => this.scanner = ExtensionSecurityScanner()
        }
    }

    public func lastResults(): ArrayList<SecurityScanResult> {
        let out = ArrayList<SecurityScanResult>()
        for (r in lastResultsList) {
            out.add(r)
        }
        return out
    }

    public func reset(): Unit {
        lastResultsList = ArrayList<SecurityScanResult>()
        scanCache.clear()
        permCache.clear()
    }

    func statKey(path: String): ?(Int64, Int64) {
        try {
            let info = FileInfo(path)
            return Some((info.lastModificationTime.toUnixTimeStamp().toMilliseconds(), info.size))
        } catch (_: Exception) {
            return None
        }
    }

    // 扫描扩展权限（带缓存）
    public func extractPermissions(extFile: String): ArrayList<String> {
        match (statKey(extFile)) {
            case None => return ArrayList<String>()
            case Some((mtime, size)) =>
                match (permCache.get(extFile)) {
                    case Some((cm, cs, perms)) =>
                        if (cm == mtime && cs == size) {
                            return perms
                        }
                    case None => ()
                }
                let perms = astExtractPermissions(extFile)
                permCache.add(extFile, (mtime, size, perms))
                return perms
        }
    }

    // 单文件扫描：应阻止加载时返回结果，否则 None
    public func scanFile(filePath: String, securityLevel: SecurityLevel): ?SecurityScanResult {
        var cached: ?SecurityScanResult = None
        match (statKey(filePath)) {
            case None => return None
            case Some((mtime, size)) =>
                match (scanCache.get(filePath)) {
                    case Some(entry) =>
                        if (entry.mtimeMs == mtime && entry.size == size) {
                            cached = Some(entry.result)
                        }
                    case None => ()
                }
        }
        let scanResult: SecurityScanResult
        match (cached) {
            case Some(r) => scanResult = r
            case None =>
                scanResult = scanner.scanFile(filePath)
                match (statKey(filePath)) {
                    case Some((mtime, size)) => scanCache.add(filePath, ScanCacheEntry(mtime, size, scanResult))
                    case None => ()
                }
        }
        lastResultsList.add(scanResult)
        match (securityLevel) {
            case Strict =>
                if (scanResult.hasCriticalOrHigh()) {
                    return Some(scanResult)
                }
            case _ => ()
        }
        return None
    }

    // 包扫描：按声明权限抑制后决定是否阻止；阻止时返回消息
    public func scanPackage(packagePath: String, declaredPermissions: ArrayList<String>,
        securityLevel: SecurityLevel): ?String {
        let packageResults = scanner.scanDirectory(packagePath)
        var hasBlocking = false
        var totalRisk: Int64 = 0
        for (scanResult in packageResults) {
            scanResult.filterByDeclaredPermissions(declaredPermissions)
            totalRisk += scanResult.riskScore
            match (securityLevel) {
                case Strict =>
                    if (scanResult.hasCriticalOrHigh()) {
                        hasBlocking = true
                    }
                case _ => ()
            }
        }
        for (r in packageResults) {
            lastResultsList.add(r)
        }
        if (hasBlocking) {
            return Some("Security scan blocked loading (total_risk_score=${totalRisk})")
        }
        return None
    }
}

