package ppc_cli_kit

import std.collection.ArrayList
import std.collection.HashMap
import std.convert.Parsable

/*
 * argv 解析器。
 * 对齐 Python: click/typer 的解析语义（typer_app.py 经由 typer 间接使用）。
 *
 * 支持：--flag、--opt=v、--opt v、-s v、-s=v、-sv、短选项聚合、
 * 反义开关（--no-x）、-- 分隔符、位置参数（必需/可选/可变长）、
 * 可重复选项（收集全部值）与 click.Choice 取值校验。
 * 未知选项、缺值、缺必需位置参数、多余位置参数均抛 UsageError（退出码 2）。
 */

// ================================ 用法错误 ================================

/*
 * 用法错误：对齐 click.exceptions.UsageError（Python 侧退出码 2）。
 * 携带 usage 行，便于上层按 click 格式渲染 "Usage: ...\nTry ... --help"。
 */
public class UsageError <: Exception {
    public let usageText: String // 用法行（不含 "Usage: " 前缀）
    public let exitCode: Int32 // 固定 EXIT_USAGE

    public init(msg!: String, usageText!: String) {
        super(msg)
        this.usageText = usageText
        this.exitCode = EXIT_USAGE
    }
}

// ================================ 解析结果 ================================

/*
 * 单命令的解析结果：开关/选项/位置参数均已按规格回填缺省值。
 */
public struct ParseResult {
    public let commandPath: String // 命令完整路径（根为空串）
    public let flagValues: HashMap<String, Bool> // 开关名 -> 值（含缺省）
    public let optionValues: HashMap<String, ?String> // 选项名 -> 值（含缺省；None 表示未给且无缺省）
    public let optionLists: HashMap<String, Array<String>> // 可重复选项名 -> 全部值
    public let positionalValues: HashMap<String, ?String> // 非可变长位置参数名 -> 值
    public let restValues: Array<String> // 可变长位置参数收集的剩余值
    public let explicitFlags: Array<String> // 显式出现过的开关名（去重，含反义形式触发的）
    public let rawArgs: Array<String> // 原始 argv（便于诊断）

    public init(commandPath!: String, flagValues!: HashMap<String, Bool>, optionValues!: HashMap<String, ?String>, optionLists!: HashMap<String, Array<String>>, positionalValues!: HashMap<String, ?String>, restValues!: Array<String>, explicitFlags!: Array<String>, rawArgs!: Array<String>) {
        this.commandPath = commandPath
        this.flagValues = flagValues
        this.optionValues = optionValues
        this.optionLists = optionLists
        this.positionalValues = positionalValues
        this.restValues = restValues
        this.explicitFlags = explicitFlags
        this.rawArgs = rawArgs
    }

    // 读取开关值（未知开关恒为 false）
    public func flag(name!: String): Bool {
        match (flagValues.get(name)) {
            case Some(b) => return b
            case None => return false
        }
    }

    // 开关是否被用户显式给出（区分「缺省 false」与「显式 --no-x」）
    public func isFlagExplicit(name!: String): Bool {
        return explicitFlags.contains(name)
    }

    // 读取选项值；None 表示未给出且无缺省
    public func opt(name!: String): ?String {
        match (optionValues.get(name)) {
            case Some(v) => return v
            case None => return None
        }
    }

    // 读取可重复选项的全部值（按出现顺序）
    public func optList(name!: String): Array<String> {
        match (optionLists.get(name)) {
            case Some(arr) => return arr
            case None => return Array<String>()
        }
    }

    // 读取非可变长位置参数；None 表示未给出且无缺省
    public func pos(name!: String): ?String {
        match (positionalValues.get(name)) {
            case Some(v) => return v
            case None => return None
        }
    }

    // 可变长位置参数的收集值
    public func restArgs(): Array<String> {
        return restValues
    }

    // 整数选项便捷读取；给出但无法解析时抛 IllegalArgumentException
    public func intOpt(name!: String): ?Int64 {
        match (opt(name: name)) {
            case Some(v) => return Some(Int64.parse(v))
            case None => return None
        }
    }

    // 浮点选项便捷读取；给出但无法解析时抛 IllegalArgumentException
    public func floatOpt(name!: String): ?Float64 {
        match (opt(name: name)) {
            case Some(v) => return Some(Float64.parse(v))
            case None => return None
        }
    }
}

// ================================ 解析器 ================================

/*
 * 解析单命令 argv（不含命令名本身）。
 *
 * 参数：
 *   spec        命令规格
 *   argv        该命令的参数序列
 *   commandPath 命令完整路径（生成 usage 用；根为空串）
 *   progName    程序名（usage 前缀）
 */
public func parse(spec: CommandSpec, argv!: Array<String>, commandPath!: String = "", progName!: String = PPC_PROG_NAME): ParseResult {
    let usageText = HelpRenderer.usageLine(progName: progName, path: commandPath, spec: spec)
    let flagValues = HashMap<String, Bool>()
    let optionValues = HashMap<String, ?String>()
    let optionLists = HashMap<String, ArrayList<String>>() // 可重复选项名 -> 全部值（构建期用可变列表）
    let positionalValues = HashMap<String, ?String>()
    let restList = ArrayList<String>()
    let explicitFlags = ArrayList<String>()

    // 预填缺省值（对齐 typer：未给出的参数回填声明缺省）
    for (f in spec.flags) {
        flagValues.add(f.name, f.defaultValue)
    }
    for (o in spec.options) {
        optionValues.add(o.name, o.defaultValue)
        if (o.multiple) {
            optionLists.add(o.name, ArrayList<String>())
        }
    }
    for (p in spec.positionals) {
        if (p.arity != PositionalArity.Variadic) {
            positionalValues.add(p.name, p.defaultValue)
        }
    }

    var posIdx: Int64 = 0 // 下一个待填充的非可变长位置参数下标
    var onlyPositional = false // 遇到 "--" 或可变长参数后，剩余 token 一律按位置参数处理
    var i: Int64 = 0
    while (i < argv.size) {
        let tok = argv[i]
        // "--" 分隔符：其后 token 全部视为位置参数（对齐 POSIX/click）
        if (!onlyPositional && tok == "--") {
            onlyPositional = true
            i += 1
            continue
        }
        // 选项形态判定："-" 单独成 token 时视为位置参数
        let looksOption = !onlyPositional && tok.size > 1 && tok.startsWith("-")
        if (looksOption && tok.startsWith("--")) {
            i = consumeLongOption(spec, tok, argv, i, usageText, flagValues, optionValues, optionLists, explicitFlags)
            continue
        }
        if (looksOption) {
            i = consumeShortCluster(spec, tok, argv, i, usageText, flagValues, optionValues, optionLists, explicitFlags)
            continue
        }
        // 位置参数
        if (posIdx < spec.positionals.size) {
            let p = spec.positionals[posIdx]
            if (p.arity == PositionalArity.Variadic) {
                // 可变长参数吞掉剩余全部 token（对齐 click nargs=-1）
                restList.add(tok)
                onlyPositional = true
                i += 1
                continue
            }
            positionalValues.add(p.name, Some(tok))
            posIdx += 1
            i += 1
            continue
        }
        throw UsageError(msg: "Got unexpected extra argument (${tok})", usageText: usageText)
    }

    // 必需位置参数缺失校验（对齐 click "Missing argument" 语义）
    for (p in spec.positionals) {
        if (p.arity == PositionalArity.Required) {
            match (positionalValues.get(p.name)) {
                case None => throw UsageError(msg: "Missing argument '${p.name}'.", usageText: usageText)
                case Some(_) => ()
            }
        }
    }

    // 可重复选项的列表转为定长数组（对齐 ParseResult 公开字段类型）
    let optionListsOut = HashMap<String, Array<String>>()
    for ((k, v) in optionLists) {
        optionListsOut.add(k, v.toArray())
    }
    return ParseResult(commandPath: commandPath, flagValues: flagValues, optionValues: optionValues, optionLists: optionListsOut, positionalValues: positionalValues, restValues: restList.toArray(), explicitFlags: explicitFlags.toArray(), rawArgs: argv)
}

/*
 * 处理一个长选项 token（--name 或 --name=value），返回推进后的索引。
 */
private func consumeLongOption(spec: CommandSpec, tok: String, argv: Array<String>, idx: Int64, usageText: String, flagValues: HashMap<String, Bool>, optionValues: HashMap<String, ?String>, optionLists: HashMap<String, ArrayList<String>>, explicitFlags: ArrayList<String>): Int64 {
    let body = tok[2..tok.size]
    var namePart = body
    var valuePart: ?String = None
    match (body.indexOf("=")) {
        case Some(eq) =>
            namePart = body[0..eq]
            valuePart = Some(body[eq + 1..body.size])
        case None => ()
    }
    if (namePart.isEmpty()) {
        throw UsageError(msg: "No such option: ${tok}", usageText: usageText)
    }
    // 布尔开关（含反义形式）
    match (spec.findFlagByLong(namePart)) {
        case Some(f) =>
            match (valuePart) {
                case Some(_) => throw UsageError(msg: "Option '--${namePart}' takes 0 values.", usageText: usageText)
                case None => ()
            }
            // 命中正向名取 true；命中反义名（no-x）取 false
            let target = namePart == f.name
            flagValues.add(f.name, target)
            if (!explicitFlags.contains(f.name)) {
                explicitFlags.add(f.name)
            }
            return idx + 1
        case None => ()
    }
    // 带值选项
    match (spec.findOptionByLong(namePart)) {
        case Some(o) =>
            var val = ""
            var i = idx
            match (valuePart) {
                case Some(v) => val = v
                case None =>
                    if (i + 1 >= argv.size) {
                        throw UsageError(msg: "Option '--${o.name}' requires an argument", usageText: usageText)
                    }
                    val = argv[i + 1]
                    i += 1
            }
            recordOptionValue(o, val, usageText, optionValues, optionLists)
            return i + 1
        case None => throw UsageError(msg: "No such option: --${namePart}", usageText: usageText)
    }
}

/*
 * 处理一个短选项簇 token（如 -v、-c8、-c=8、-vq），返回推进后的索引。
 * 簇内遇到带值短选项时：簇剩余部分为其值（剥去前导 '='），否则取下一 argv token。
 */
private func consumeShortCluster(spec: CommandSpec, tok: String, argv: Array<String>, idx: Int64, usageText: String, flagValues: HashMap<String, Bool>, optionValues: HashMap<String, ?String>, optionLists: HashMap<String, ArrayList<String>>, explicitFlags: ArrayList<String>): Int64 {
    let cluster = tok[1..tok.size]
    var j: Int64 = 0
    var i = idx
    while (j < cluster.size) {
        let ch = cluster[j..j + 1]
        match (spec.findFlagByShort(ch)) {
            case Some(f) =>
                flagValues.add(f.name, true)
                if (!explicitFlags.contains(f.name)) {
                    explicitFlags.add(f.name)
                }
                j += 1
                continue
            case None => ()
        }
        match (spec.findOptionByShort(ch)) {
            case Some(o) =>
                var val = ""
                if (j + 1 < cluster.size) {
                    val = cluster[j + 1..cluster.size]
                    if (val.startsWith("=")) {
                        val = val[1..val.size]
                    }
                } else {
                    if (i + 1 >= argv.size) {
                        throw UsageError(msg: "Option '-${ch}' requires an argument", usageText: usageText)
                    }
                    val = argv[i + 1]
                    i += 1
                }
                recordOptionValue(o, val, usageText, optionValues, optionLists)
                j = cluster.size // 簇处理结束
                continue
            case None => throw UsageError(msg: "No such option: -${ch}", usageText: usageText)
        }
    }
    return i + 1
}

/*
 * 记录一次选项取值：校验 choices、回填单值与多值列表。
 */
private func recordOptionValue(o: OptionSpec, val: String, usageText: String, optionValues: HashMap<String, ?String>, optionLists: HashMap<String, ArrayList<String>>): Unit {
    var value = val // 大小写不敏感匹配时可能回写声明侧的规范取值，故引入可变局部量
    // 取值约束校验（对齐 click.Choice，支持大小写不敏感匹配并回写规范取值）
    match (o.choices) {
        case Some(cs) =>
            var accepted = cs.contains(value)
            if (!accepted && !o.choiceCaseSensitive) {
                let lowerVal = value.toAsciiLower()
                for (c in cs) {
                    if (c.toAsciiLower() == lowerVal) {
                        accepted = true
                        value = c // 对齐 click：大小写不敏感时回写声明侧的规范取值
                        break
                    }
                }
            }
            if (!accepted) {
                var quoted = StringBuilder()
                for (k in 0..cs.size) {
                    if (k > 0) {
                        quoted.append(", ")
                    }
                    quoted.append("'${cs[k]}'")
                }
                throw UsageError(msg: "Invalid value for '--${o.name}': '${val}' is not one of ${quoted.toString()}.", usageText: usageText)
            }
        case None => ()
    }
    if (o.multiple) {
        match (optionLists.get(o.name)) {
            case Some(arr) => arr.add(value)
            case None =>
                let arr = ArrayList<String>()
                arr.add(value)
                optionLists.add(o.name, arr)
        }
    }
    // 单值槽始终记录最后一次出现（多值场景另有 optList 取全量）
    optionValues.add(o.name, Some(value))
}
