package ppc_cli_kit

/*
 * 退出码常量与错误码映射。
 * 对齐 Python: src/core/exceptions.py::_DEFAULT_EXIT_CODES 与 docs/exit-codes.md 的退出码规约，
 * 以及 Python sys.exit 语义（0 成功 / 1 一般错误 / 2 用法错误）。
 */

// 成功 / 正常工作（即使「无操作」）
public const EXIT_SUCCESS: Int32 = 0

// 业务错误（TTS 调用失败、文件 IO 等），对应 ErrorCodes.E_BUSINESS
public const EXIT_GENERAL: Int32 = 1

// 用法错误（未知选项、缺参数等），对齐 click.exceptions.UsageError
public const EXIT_USAGE: Int32 = 2

// 网络 / 外部依赖错误（edge-tts），对应 ErrorCodes.E_NETWORK
public const EXIT_NETWORK: Int32 = 3

// 权限错误（无法写输出目录等）
public const EXIT_PERMISSION: Int32 = 4

// 配置错误（配置缺失 / 无法解析），对应 E_CONFIG_MISSING / E_CONFIG_INVALID
public const EXIT_CONFIG: Int32 = 5

/*
 * 退出码枚举：便于在业务代码中以类型化方式表达退出意图。
 */
public enum CliExit {
    | Success // 成功
    | General // 业务错误
    | Usage // 用法错误
    | Network // 网络错误
    | Permission // 权限错误
    | Config // 配置错误

    // 转为进程退出码数值
    public func toInt32(): Int32 {
        match (this) {
            case Success => return EXIT_SUCCESS
            case General => return EXIT_GENERAL
            case Usage => return EXIT_USAGE
            case Network => return EXIT_NETWORK
            case Permission => return EXIT_PERMISSION
            case Config => return EXIT_CONFIG
        }
    }

    // 人类可读名称（诊断输出用）
    public func label(): String {
        match (this) {
            case Success => return "success"
            case General => return "general"
            case Usage => return "usage"
            case Network => return "network"
            case Permission => return "permission"
            case Config => return "config"
        }
    }
}

/*
 * 依据业务错误码返回默认退出码。
 * 对齐 Python: src/core/exceptions.py::default_exit_code。
 *
 * 参数 errCode 取值与 Python ErrorCodes 枚举一致：
 *   E_INPUT_NOT_FOUND / E_INPUT_EMPTY → 2
 *   E_CONFIG_MISSING / E_CONFIG_INVALID → 5
 *   E_NETWORK → 3
 *   E_BUSINESS → 1
 *   其余（含未知）→ 1
 */
public func defaultExitCode(errCode: String): Int32 {
    match (errCode) {
        case "E_INPUT_NOT_FOUND" => return EXIT_USAGE
        case "E_INPUT_EMPTY" => return EXIT_USAGE
        case "E_CONFIG_MISSING" => return EXIT_CONFIG
        case "E_CONFIG_INVALID" => return EXIT_CONFIG
        case "E_NETWORK" => return EXIT_NETWORK
        case "E_BUSINESS" => return EXIT_GENERAL
        case _ => return EXIT_GENERAL
    }
}

/*
 * 判断退出码是否表示成功（0）。
 * 对齐 Python 中 `sys.exit(code)` 后脚本检查 `code == 0` 的惯例。
 */
public func isSuccessfulExit(code: Int32): Bool {
    return code == EXIT_SUCCESS
}
