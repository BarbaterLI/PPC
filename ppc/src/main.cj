package ppc

/*
 * ppc 主入口（M4 / T4.1）。
 *
 * 用法：
 *   ppc convert <input.txt> [output.mp3] [--voice V] [--resume]
 *   ppc batch <indir> <outdir>
 *   ppc split <input.txt> [outdir]
 *   ppc config [list|get KEY|set KEY VALUE]
 *   ppc doctor / voices / help / version
 *   ppc p0-1  （M0 PoC：Edge TTS 联网全链路验证）
 */

import std.collection.ArrayList
import std.env.getVariable
import std.env.getWorkingDirectory
import std.fs.File
import std.fs.Directory
import std.fs.exists
import std.fs.removeIfExists
import ppc_cli_kit.*
import ppc_ansi.setNoColor
import ppc_ansi.setNoEmoji
import ppc_engines.*
import ppc_update.maybeUpdateNotice
import ppc_update.NO_UPDATE_CHECK_FLAG
import std.env.getVariable

main(args: Array<String>): Int64 {
    // PoC 兼容入口（M0 验证运行器）
    if (args.size > 0 && (args[0] == "p0-1" || args[0] == "all")) {
        return runP01()
    }
    // 根级全局开关（dispatch 前生效：--json/--quiet/--no-color/--no-emoji）
    var jsonMode = false
    for (a in args) {
        if (a == "--json") {
            setGlobalMode(json: true)
            jsonMode = true
        }
        if (a == "--quiet" || a == "-q") {
            setGlobalMode(quiet: true)
        }
        if (a == "--no-color") {
            setNoColor(true)
        }
        if (a == "--no-emoji") {
            setNoEmoji(true)
        }
    }
    let registry = buildCommandRegistry()
    let outcome = dispatch(registry, argv: args)
    // 输出
    for (l in outcomeLines(outcome)) {
        println(l)
    }
    for (l in outcomeErrorLines(outcome)) {
        println(l)
    }
    let code = executeOutcome(registry, outcome)
    // 手动更新检查：命令输出完成后提示（绝不自动下载/安装；失败静默）
    for (l in maybeUpdateNotice(args, jsonMode)) {
        println(l)
    }
    Int64(code)
}

// 从分发结果提取显式全局开关（Invoked 附带根级开关）
func explicitGlobalFlags(outcome: CliOutcome): Array<String> {
    match (outcome) {
        case Invoked(_, _, rootFlags) => rootFlags
        case _ => Array<String>()
    }
}
