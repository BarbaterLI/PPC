package ppc_cli_kit

/*
 * 参数与命令规格描述。
 * 对齐 Python: src/cli/typer_app.py 与 src/cli/commands/ 各命令的
 * typer.Option / typer.Argument / typer.Typer 声明。
 */

// ================================ 位置参数元数 ================================

/*
 * 位置参数的元数（对齐 click 的 nargs 语义）。
 */
public enum PositionalArity {
    | Required // 必需：缺失时报用法错误
    | Optional // 可选：可带缺省值
    | Variadic // 可变长：收集剩余全部参数
}

// 元数名称（判等实现用）
private func arityName(a: PositionalArity): String {
    match (a) {
        case Required => "required"
        case Optional => "optional"
        case Variadic => "variadic"
    }
}

// 仓颉枚举默认不携带判等运算，此处显式实现（!= 由 Equatable 默认提供）
extend PositionalArity <: Equatable<PositionalArity> {
    public operator func ==(that: PositionalArity): Bool {
        arityName(this) == arityName(that)
    }
}

// ================================ 布尔开关 ================================

/*
 * 布尔开关：对应 typer.Option(False, "--flag") 或 "--x/--no-x" 双形式。
 */
public struct FlagSpec {
    public let name: String // 长名（不含 --，如 verbose / no-color）
    public let shortName: ?String // 短名（不含 -，如 v）
    public let help: String // 帮助文案
    public let defaultValue: Bool // 缺省值
    public let negativeName: ?String // 反义长名（如 strict 的 no-strict）

    public init(name!: String, shortName!: ?String = None, help!: String = "", defaultValue!: Bool = false, negativeName!: ?String = None) {
        this.name = name
        this.shortName = shortName
        this.help = help
        this.defaultValue = defaultValue
        this.negativeName = negativeName
    }
}

// ================================ 带值选项 ================================

/*
 * 带值选项：对应 typer.Option(默认值, "--opt")；支持短名、缺省值、
 * 可重复出现（对齐 list[str] 型 Option）与取值约束（对齐 click.Choice）。
 */
public struct OptionSpec {
    public let name: String // 长名（不含 --，如 voice）
    public let shortName: ?String // 短名（不含 -，如 c）
    public let help: String // 帮助文案
    public let valueName: String // 帮助表中的占位名（TEXT / INTEGER / FLOAT）
    public let defaultValue: ?String // 缺省值；None 表示无缺省
    public let multiple: Bool // 是否允许重复出现并收集全部值
    public let choices: ?Array<String> // 合法取值集合；None 表示不限制
    public let choiceCaseSensitive: Bool // 取值约束是否区分大小写（对齐 click.Choice(case_sensitive=...)）

    public init(name!: String, shortName!: ?String = None, help!: String = "", valueName!: String = "TEXT", defaultValue!: ?String = None, multiple!: Bool = false, choices!: ?Array<String> = None, choiceCaseSensitive!: Bool = true) {
        this.name = name
        this.shortName = shortName
        this.help = help
        this.valueName = valueName
        this.defaultValue = defaultValue
        this.multiple = multiple
        this.choices = choices
        this.choiceCaseSensitive = choiceCaseSensitive
    }
}

// ================================ 位置参数 ================================

/*
 * 位置参数：对应 typer.Argument。
 */
public struct PositionalSpec {
    public let name: String // 显示名（惯例大写，如 INPUT）
    public let help: String // 帮助文案
    public let arity: PositionalArity // 元数
    public let defaultValue: ?String // 缺省值（Optional 元数时可携带）

    public init(name!: String, help!: String = "", arity!: PositionalArity = PositionalArity.Required, defaultValue!: ?String = None) {
        this.name = name
        this.help = help
        this.arity = arity
        this.defaultValue = defaultValue
    }
}

// ================================ 命令规格 ================================

/*
 * 命令规格：叶子命令或命令组（对齐 typer.Typer 子应用）。
 * handler 为命令体入口；骨架阶段统一为 TODO 空实现（返回 0）。
 */
public struct CommandSpec {
    public let name: String // 叶名（convert / node）
    public let help: String // 一行简述（父命令帮助表用）
    public let longHelp: String // 详细描述（本命令 --help 正文，可含换行）
    public let isGroup: Bool // 是否为命令组（含子命令）
    public let hidden: Bool // 是否隐藏于 --help（对齐 add_typer(hidden=True)）
    public let flags: Array<FlagSpec> // 布尔开关
    public let options: Array<OptionSpec> // 带值选项
    public let positionals: Array<PositionalSpec> // 位置参数
    public let handler: (ParseResult) -> Int64 // 命令体（返回退出码）

    public init(name!: String, help!: String = "", longHelp!: String = "", isGroup!: Bool = false, hidden!: Bool = false, flags!: Array<FlagSpec> = Array<FlagSpec>(), options!: Array<OptionSpec> = Array<OptionSpec>(), positionals!: Array<PositionalSpec> = Array<PositionalSpec>(), handler!: (ParseResult) -> Int64 = { _ => 0 }) {
        this.name = name
        this.help = help
        this.longHelp = longHelp
        this.isGroup = isGroup
        this.hidden = hidden
        this.flags = flags
        this.options = options
        this.positionals = positionals
        this.handler = handler
    }

    // 命令组便捷构造（对齐 typer.Typer(help=...) + add_typer）
    public static func group(name!: String, help!: String, longHelp!: String = "", hidden!: Bool = false, flags!: Array<FlagSpec> = Array<FlagSpec>(), options!: Array<OptionSpec> = Array<OptionSpec>()): CommandSpec {
        return CommandSpec(name: name, help: help, longHelp: longHelp, isGroup: true, hidden: hidden, flags: flags, options: options, positionals: Array<PositionalSpec>(), handler: { _ => 0 })
    }

    // 叶子命令便捷构造
    public static func command(name!: String, help!: String, longHelp!: String = "", hidden!: Bool = false, flags!: Array<FlagSpec> = Array<FlagSpec>(), options!: Array<OptionSpec> = Array<OptionSpec>(), positionals!: Array<PositionalSpec> = Array<PositionalSpec>(), handler!: (ParseResult) -> Int64 = { _ => 0 }): CommandSpec {
        return CommandSpec(name: name, help: help, longHelp: longHelp, isGroup: false, hidden: hidden, flags: flags, options: options, positionals: positionals, handler: handler)
    }

    // 依据长名（不含 --）查找布尔开关；反义长名（no-x）同样命中
    public func findFlagByLong(longName: String): ?FlagSpec {
        for (f in flags) {
            if (f.name == longName) {
                return Some(f)
            }
            match (f.negativeName) {
                case Some(neg) =>
                    if (neg == longName) {
                        return Some(f)
                    }
                case None => ()
            }
        }
        return None
    }

    // 依据长名（不含 --）查找带值选项
    public func findOptionByLong(longName: String): ?OptionSpec {
        for (o in options) {
            if (o.name == longName) {
                return Some(o)
            }
        }
        return None
    }

    // 依据短名（单字符，不含 -）查找布尔开关
    public func findFlagByShort(shortName: String): ?FlagSpec {
        for (f in flags) {
            match (f.shortName) {
                case Some(s) =>
                    if (s == shortName) {
                        return Some(f)
                    }
                case None => ()
            }
        }
        return None
    }

    // 依据短名（单字符，不含 -）查找带值选项
    public func findOptionByShort(shortName: String): ?OptionSpec {
        for (o in options) {
            match (o.shortName) {
                case Some(s) =>
                    if (s == shortName) {
                        return Some(o)
                    }
                case None => ()
            }
        }
        return None
    }

    // 布尔开关数量（诊断/测试用）
    public func flagCount(): Int64 {
        return flags.size
    }

    // 带值选项数量（诊断/测试用）
    public func optionCount(): Int64 {
        return options.size
    }

    // 位置参数数量（诊断/测试用）
    public func positionalCount(): Int64 {
        return positionals.size
    }
}
