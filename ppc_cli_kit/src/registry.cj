package ppc_cli_kit

import std.collection.ArrayList
import std.collection.HashMap
import std.env.getStdErr
import std.sort.sort

/*
 * 命令注册表与 CLI 分发。
 * 对齐 Python: src/cli/app_registration.py（子应用注册）、
 * typer_app.py 的 add_typer 调用树与 run() 的退出码语义。
 */

// ================================ 匹配结果 ================================

/*
 * argv 与命令树的匹配结果。
 * rest 为去除命令名 token 后、交给命令自身解析的参数序列；
 * rootSwitches 为出现在命令名之前的根级开关（如 --json）。
 */
public enum CommandMatch {
    | NoCommand(Array<String>) // 无命令 token（根调用）；负载为根级开关
    | Matched(String, Array<String>, Array<String>) // (路径, 剩余参数, 根级开关)
    | UnknownToken(String) // 首个非选项 token 不是已注册命令
    | UnknownRootOption(String) // 命令名之前出现未知选项
}

// ================================ 分发结果 ================================

/*
 * 一次 CLI 调用的分发结果（纯数据，不产生副作用；由调用方决定打印与退出）。
 */
public enum CliOutcome {
    | RootHelp(String) // 根帮助文本（退出码 0）
    | CommandHelp(String, String) // (命令路径, 帮助文本)（退出码 0）
    | VersionCard(Array<String>) // 版本卡片（退出码 0）
    | Welcome(Array<String>) // 无子命令时的欢迎页（退出码 0，对齐 Python show_welcome）
    | Invoked(String, ParseResult, Array<String>) // (命令路径, 解析结果, 根级开关)
    | UnknownCommand(String, String) // (命令名, 根 usage 行)（退出码 2）
    | UnknownOption(String, String) // (选项名, 根 usage 行)（退出码 2）
    | UsageFailure(UsageError) // 用法错误（退出码 2）
}

// ================================ 注册表 ================================

/*
 * 命令注册表：注册 / 查找 / 列举 / 帮助分发。
 * 命令以完整路径（空格分隔）为键，如 "convert"、"dist node"；
 * 支持别名（如 distributed → dist，对齐 add_typer 同一子应用双名注册）。
 */
public class CommandRegistry {
    private let commands = HashMap<String, CommandSpec>() // 完整路径 -> 规格
    private let childPaths = HashMap<String, ArrayList<String>>() // 父路径 -> 子路径（注册序）
    private let aliases = HashMap<String, String>() // 别名 -> 真实路径
    private let rootSpec: CommandSpec // 根规格（公共开关）

    public init(root!: CommandSpec = defaultRootSpec()) {
        this.rootSpec = root
        this.childPaths.add("", ArrayList<String>())
    }

    // 根规格
    public func root(): CommandSpec {
        return rootSpec
    }

    /*
     * 注册命令，返回完整路径。
     * parent 为父命令路径（根为空串）；重名或父命令未注册抛 IllegalArgumentException。
     */
    public func register(parent!: String = "", spec!: CommandSpec): String {
        var realParent = ""
        if (parent != "") {
            match (resolve(path: parent)) {
                case Some(p) => realParent = p
                case None => throw IllegalArgumentException("父命令未注册: ${parent}")
            }
        }
        let key = if (realParent == "") {
            spec.name
        } else {
            realParent + " " + spec.name
        }
        if (commands.contains(key) || aliases.contains(key)) {
            throw IllegalArgumentException("命令已注册: ${key}")
        }
        commands.add(key, spec)
        childListOf(realParent).add(key)
        return key
    }

    /*
     * 覆盖已注册命令（同名 spec 换 handler 等；不存在则按新注册）。
     */
    public func replace(parent!: String = "", spec!: CommandSpec): String {
        var realParent = ""
        if (parent != "") {
            match (resolve(path: parent)) {
                case Some(p) => realParent = p
                case None => throw IllegalArgumentException("父命令未注册: ${parent}")
            }
        }
        let key = if (realParent == "") {
            spec.name
        } else {
            realParent + " " + spec.name
        }
        if (commands.contains(key)) {
            commands.add(key, spec) // 覆盖
            return key
        }
        if (aliases.contains(key)) {
            throw IllegalArgumentException("命令已注册为别名: ${key}")
        }
        commands.add(key, spec)
        childListOf(realParent).add(key)
        key
    }

    /*
     * 注册别名（对齐 Python add_typer(dist_app, name="distributed", hidden=True)）。
     */
    public func registerAlias(alias!: String, target!: String): Unit {
        if (alias == "" || target == "") {
            throw IllegalArgumentException("别名与目标路径均不能为空")
        }
        match (resolve(path: target)) {
            case Some(_) => ()
            case None => throw IllegalArgumentException("别名目标未注册: ${target}")
        }
        if (commands.contains(alias) || aliases.contains(alias)) {
            throw IllegalArgumentException("路径冲突: ${alias}")
        }
        aliases.add(alias, target)
    }

    /*
     * 解析路径为真实路径（穿透别名；含前缀别名，如 "distributed node" → "dist node"）。
     * 根（空串）返回 Some("")；未注册返回 None。
     */
    public func resolve(path!: String): ?String {
        if (path == "") {
            return Some("")
        }
        if (commands.contains(path)) {
            return Some(path)
        }
        match (aliases.get(path)) {
            case Some(t) => return Some(t)
            case None => ()
        }
        // 前缀别名：仅替换首个路径段（maxSplits=2 → 保留余下全部段）
        let parts = path.split(" ", 2, removeEmpty: false)
        if (parts.size == 2) {
            match (aliases.get(parts[0])) {
                case Some(t) =>
                    let candidate = t + " " + parts[1]
                    if (commands.contains(candidate)) {
                        return Some(candidate)
                    }
                case None => ()
            }
        }
        return None
    }

    // 查找命令规格（根返回根规格；穿透别名）
    public func lookup(path!: String): ?CommandSpec {
        if (path == "") {
            return Some(rootSpec)
        }
        match (resolve(path: path)) {
            case Some(p) => return commands.get(p)
            case None => return None
        }
    }

    // 路径是否已注册（含别名与根）
    public func contains(path!: String): Bool {
        match (resolve(path: path)) {
            case Some(_) => return true
            case None => return false
        }
    }

    // 已注册命令数（不含别名与根）
    public func commandCount(): Int64 {
        return commands.size
    }

    // 别名数
    public func aliasCount(): Int64 {
        return aliases.size
    }

    // 直接子命令（注册序，含隐藏命令）
    public func subcommands(parent!: String): Array<CommandSpec> {
        let realParent = match (resolve(path: parent)) {
            case Some(p) => p
            case None => ""
        }
        var arr = ArrayList<CommandSpec>()
        match (childPaths.get(realParent)) {
            case Some(list) =>
                for (key in list) {
                    match (commands.get(key)) {
                        case Some(spec) => arr.add(spec)
                        case None => ()
                    }
                }
            case None => ()
        }
        return arr.toArray()
    }

    // 直接子命令（注册序，过滤 hidden）
    public func visibleSubcommands(parent!: String): Array<CommandSpec> {
        var arr = ArrayList<CommandSpec>()
        for (spec in subcommands(parent: parent)) {
            if (!spec.hidden) {
                arr.add(spec)
            }
        }
        return arr.toArray()
    }

    // 顶层命令（过滤 hidden）
    public func rootCommands(): Array<CommandSpec> {
        return visibleSubcommands(parent: "")
    }

    // 全部已注册路径（含别名，字典序）
    public func allPaths(): Array<String> {
        var arr = ArrayList<String>()
        for ((k, _) in commands) {
            arr.add(k)
        }
        for ((a, _) in aliases) {
            arr.add(a)
        }
        sort(arr)
        return arr.toArray()
    }

    // 路径是否为命令组
    public func isGroup(path!: String): Bool {
        match (lookup(path: path)) {
            case Some(spec) => return spec.isGroup
            case None => return false
        }
    }

    /*
     * 帮助分发：渲染指定命令的帮助文本；未找到返回 None。
     */
    public func helpText(path!: String, progName!: String = PPC_PROG_NAME): ?String {
        let renderer = HelpRenderer(registry: this, progName: progName)
        if (path == "") {
            return Some(renderer.renderRoot())
        }
        return renderer.renderCommand(path: path)
    }

    // 父路径的子路径列表（按需创建）
    private func childListOf(parent: String): ArrayList<String> {
        match (childPaths.get(parent)) {
            case Some(l) => return l
            case None =>
                let l = ArrayList<String>()
                childPaths.add(parent, l)
                return l
        }
    }

    /*
     * 从参数序列推断命令：跳过根级选项；首个非选项 token 必须命中顶层命令，
     * 组命令可继续向子命令延伸（对齐 click 的组解析顺序）。
     */
    public func matchCommand(argv!: Array<String>): CommandMatch {
        let rootSpecNow = rootSpec
        let rootSwitches = ArrayList<String>()
        let restTokens = ArrayList<String>()
        var path = ""
        var i: Int64 = 0
        while (i < argv.size) {
            let tok = argv[i]
            if (tok == "--") {
                if (path == "") {
                    // 根级 "--"：仅终止根选项解析，后续 token 仍参与命令匹配（对齐 click）
                    i += 1
                    continue
                }
                // 命令内 "--"：之后不再做命令匹配，剩余 token 原样交给命令解析
                i += 1
                while (i < argv.size) {
                    restTokens.add(argv[i])
                    i += 1
                }
                break
            }
            if (tok.startsWith("-") && tok.size > 1) {
                if (path == "") {
                    // 根级选项：识别为根开关则剔除，否则报告未知选项
                    let used = classifyRootOption(rootSpecNow, tok, argv, i)
                    if (used == 0) {
                        return UnknownRootOption(rootUnknownOptionName(rootSpecNow, tok))
                    }
                    rootSwitches.add(tok)
                    if (used == 2) {
                        rootSwitches.add(argv[i + 1])
                        i += 1
                    }
                    i += 1
                    continue
                }
                restTokens.add(tok)
                i += 1
                continue
            }
            // 非选项 token：命令名候选
            if (path == "") {
                match (resolve(path: tok)) {
                    case Some(p) => path = p
                    case None => return UnknownToken(tok)
                }
                i += 1
                continue
            }
            let childKey = path + " " + tok
            match (resolve(path: childKey)) {
                case Some(p) =>
                    path = p
                    i += 1
                    continue
                case None => ()
            }
            // 不是子命令：视为命令自身的参数（组的场景由解析器报错）
            restTokens.add(tok)
            i += 1
        }
        if (path == "") {
            return NoCommand(rootSwitches.toArray())
        }
        return Matched(path, restTokens.toArray(), rootSwitches.toArray())
    }
}

// ================================ 根级选项识别 ================================

/*
 * 判定根级选项 token 的消耗数：0=未知选项，1=开关或值内联，2=选项 + 独立值 token。
 */
private func classifyRootOption(rootSpec: CommandSpec, tok: String, argv: Array<String>, idx: Int64): Int64 {
    if (tok.startsWith("--")) {
        let body = tok[2..tok.size]
        var namePart = body
        match (body.indexOf("=")) {
            case Some(eq) => namePart = body[0..eq]
            case None => ()
        }
        if (namePart == "") {
            return 0
        }
        match (rootSpec.findFlagByLong(namePart)) {
            case Some(_) => return 1
            case None => ()
        }
        match (rootSpec.findOptionByLong(namePart)) {
            case Some(_) =>
                match (body.indexOf("=")) {
                    case Some(_) => return 1
                    case None =>
                        if (idx + 1 < argv.size) {
                            return 2
                        }
                        return 1
                }
            case None => ()
        }
        return 0
    }
    // 短选项簇：全部字符均需命中根级开关/选项
    let cluster = tok[1..tok.size]
    var j: Int64 = 0
    while (j < cluster.size) {
        let ch = cluster[j..j + 1]
        match (rootSpec.findFlagByShort(ch)) {
            case Some(_) =>
                j += 1
                continue
            case None => ()
        }
        match (rootSpec.findOptionByShort(ch)) {
            case Some(_) =>
                if (j + 1 < cluster.size) {
                    return 1 // 值内联在簇内
                }
                if (idx + 1 < argv.size) {
                    return 2 // 值取下一 token
                }
                return 1
            case None => return 0
        }
    }
    return 1
}

/*
 * 计算未知根级选项的展示名（长选项取名字部分；短簇取首个未知字符）。
 */
private func rootUnknownOptionName(rootSpec: CommandSpec, tok: String): String {
    if (tok.startsWith("--")) {
        let body = tok[2..tok.size]
        var namePart = body
        match (body.indexOf("=")) {
            case Some(eq) => namePart = body[0..eq]
            case None => ()
        }
        if (namePart == "") {
            return tok
        }
        var known = false
        match (rootSpec.findFlagByLong(namePart)) {
            case Some(_) => known = true
            case None => ()
        }
        if (!known) {
            match (rootSpec.findOptionByLong(namePart)) {
                case Some(_) => known = true
                case None => ()
            }
        }
        if (!known) {
            return "--" + namePart
        }
        return tok
    }
    let cluster = tok[1..tok.size]
    var j: Int64 = 0
    while (j < cluster.size) {
        let ch = cluster[j..j + 1]
        var known = false
        match (rootSpec.findFlagByShort(ch)) {
            case Some(_) => known = true
            case None => ()
        }
        if (!known) {
            match (rootSpec.findOptionByShort(ch)) {
                case Some(_) => known = true
                case None => ()
            }
        }
        if (!known) {
            return "-" + ch
        }
        j += 1
    }
    return tok
}

// ================================ 分发 ================================

/*
 * 分发 argv：推断命令、识别帮助/版本请求、解析参数。
 * 纯函数：不打印、不退出，副作用留给 runCli / 调用方。
 * 对齐 Python typer_app.run() 的判定顺序：
 *   - "--help"/"-h" 出现位置之前的 token 参与命令匹配；
 *   - 根级 --version/-V 拦截为版本卡片；
 *   - 无子命令渲染欢迎页（退出码 0）；
 *   - 组命令无子命令时渲染组帮助（对齐 typer 组默认 no_args_is_help）。
 */
public func dispatch(registry: CommandRegistry, argv!: Array<String>, progName!: String = PPC_PROG_NAME): CliOutcome {
    let renderer = HelpRenderer(registry: registry, progName: progName)
    let rootUsage = HelpRenderer.usageLine(progName: progName, path: "", spec: registry.root())
    var helpIdx: ?Int64 = None
    for (i in 0..argv.size) {
        let t = argv[i]
        // "--" 之后的 token 不再是选项，--help 也不再生效（对齐 click）
        if (t == "--") {
            break
        }
        if (t == "--help" || t == "-h") {
            helpIdx = Some(i)
            break
        }
    }
    var scope = argv
    match (helpIdx) {
        case Some(hi) => scope = argv[0..hi]
        case None => ()
    }
    match (registry.matchCommand(argv: scope)) {
        case UnknownToken(name) => return UnknownCommand(name, rootUsage)
        case UnknownRootOption(name) => return UnknownOption(name, rootUsage)
        case NoCommand(switches) =>
            if (hasVersionSwitch(switches)) {
                return VersionCard(versionCardLines())
            }
            match (helpIdx) {
                case Some(_) => return RootHelp(renderer.renderRoot())
                case None => return Welcome(welcomeLines())
            }
        case Matched(path, rest, switches) =>
            if (hasVersionSwitch(switches)) {
                return VersionCard(versionCardLines())
            }
            match (helpIdx) {
                case Some(_) => return CommandHelp(path, renderer.renderCommand(path: path).getOrThrow())
                case None => ()
            }
            let spec = registry.lookup(path: path).getOrThrow()
            // 组命令无子命令：渲染组帮助（对齐 typer 组的 no_args_is_help）
            if (spec.isGroup && rest.size == 0) {
                return CommandHelp(path, renderer.renderCommand(path: path).getOrThrow())
            }
            // 组命令收到未知子命令：对齐 click "No such command"（退出码 2）
            if (spec.isGroup) {
                let groupUsage = HelpRenderer.usageLine(progName: progName, path: path, spec: spec)
                for (t in rest) {
                    if (t == "--") {
                        break
                    }
                    // 跳过选项 token（含其独立取值场景由解析器兜底报错）
                    if (t.startsWith("-") && t.size > 1) {
                        continue
                    }
                    match (registry.resolve(path: path + " " + t)) {
                        case Some(_) => ()
                        case None => return UnknownCommand(t, groupUsage)
                    }
                    break
                }
            }
            try {
                let result = parse(spec, argv: rest, commandPath: path, progName: progName)
                return Invoked(path, result, switches)
            } catch (e: UsageError) {
                return UsageFailure(e)
            }
    }
}

// 根级开关中是否含版本请求（--version 或短簇中的 V）
private func hasVersionSwitch(switches: Array<String>): Bool {
    for (t in switches) {
        if (t == "--version") {
            return true
        }
        if (t.startsWith("-") && !t.startsWith("--")) {
            let cluster = t[1..t.size]
            for (r in cluster.toRuneArray()) {
                if (r == r'V') {
                    return true
                }
            }
        }
    }
    return false
}

/*
 * 执行分发结果：命令体返回值即退出码；错误类结果按退出码规约返回。
 * 对齐 Python: typer.Exit(code) / sys.exit 语义。
 */
public func executeOutcome(registry: CommandRegistry, outcome: CliOutcome): Int32 {
    match (outcome) {
        case Invoked(path, result, _) =>
            match (registry.lookup(path: path)) {
                case Some(spec) => return Int32(spec.handler(result))
                case None => return EXIT_GENERAL
            }
        case UnknownCommand(_, _) => return EXIT_USAGE
        case UnknownOption(_, _) => return EXIT_USAGE
        case UsageFailure(e) => return e.exitCode
        case RootHelp(_) => return EXIT_SUCCESS
        case CommandHelp(_, _) => return EXIT_SUCCESS
        case VersionCard(_) => return EXIT_SUCCESS
        case Welcome(_) => return EXIT_SUCCESS
    }
}

/*
 * 分发结果的标准输出行（帮助/版本/欢迎页；错误类结果为空）。
 */
public func outcomeLines(outcome: CliOutcome): Array<String> {
    match (outcome) {
        case RootHelp(text) => return splitTextLines(text)
        case CommandHelp(_, text) => return splitTextLines(text)
        case VersionCard(lines) => return lines
        case Welcome(lines) => return lines
        case Invoked(_, _, _) => return Array<String>()
        case UnknownCommand(_, _) => return Array<String>()
        case UnknownOption(_, _) => return Array<String>()
        case UsageFailure(_) => return Array<String>()
    }
}

/*
 * 分发结果的错误输出行（对齐 click 的三行错误格式：
 *   Usage: ... / Try 'xxx --help' for help. / Error: ...）。
 */
public func outcomeErrorLines(outcome: CliOutcome, progName!: String = PPC_PROG_NAME): Array<String> {
    match (outcome) {
        case UnknownCommand(name, usage) =>
            return ["Usage: ${usage}", "Try '${commandPrefix(usage, progName)} --help' for help.", "Error: No such command '${name}'."]
        case UnknownOption(name, usage) =>
            return ["Usage: ${usage}", "Try '${commandPrefix(usage, progName)} --help' for help.", "Error: No such option: ${name}"]
        case UsageFailure(e) =>
            return ["Usage: ${e.usageText}", "Try '${commandPrefix(e.usageText, progName)} --help' for help.", "Error: ${e.message}"]
        case RootHelp(_) => return Array<String>()
        case CommandHelp(_, _) => return Array<String>()
        case VersionCard(_) => return Array<String>()
        case Welcome(_) => return Array<String>()
        case Invoked(_, _, _) => return Array<String>()
    }
}

// 从 usage 行提取命令前缀（去掉形如 " [OPTIONS] ..." 的尾段）
private func commandPrefix(usageText: String, progName: String): String {
    match (usageText.indexOf(" [OPTIONS]")) {
        case Some(i) => return usageText[0..i]
        case None => return progName
    }
}

// 按换行拆分为行数组（先去除结尾换行，保留正文中的空行）
private func splitTextLines(text: String): Array<String> {
    var body = text
    while (body.endsWith("\n")) {
        body = body[0..body.size - 1]
    }
    if (body == "") {
        return Array<String>()
    }
    return body.split("\n", removeEmpty: false)
}

// ================================ 入口 ================================

/*
 * CLI 主入口：分发 -> 打印 -> 执行命令体 -> 返回退出码。
 * 对齐 Python: typer_app.run() 的输出与退出码语义：
 *   帮助/版本/欢迎页走标准输出并返回 0；
 *   用法错误按 click 三行格式走标准错误并返回 2；
 *   命令体抛出的未知异常包装为一般错误（退出码 1）。
 */
public func runCli(registry!: CommandRegistry, argv!: Array<String>, progName!: String = PPC_PROG_NAME): Int32 {
    let outcome = dispatch(registry, argv: argv, progName: progName)
    for (line in outcomeLines(outcome)) {
        println(line)
    }
    let errLines = outcomeErrorLines(outcome, progName: progName)
    let err = getStdErr()
    for (line in errLines) {
        err.write(line + "\n")
    }
    try {
        return executeOutcome(registry, outcome)
    } catch (e: UsageError) {
        err.write("Usage: ${e.usageText}\n")
        err.write("Error: ${e.message}\n")
        return e.exitCode
    } catch (e: Exception) {
        // 对齐 Python run() 将未知异常包装为 E_BUSINESS（退出码 1）
        err.write("Error: ${e.message}\n")
        err.write("Hint: 使用 --verbose 查看详细错误信息\n")
        return EXIT_GENERAL
    }
}
