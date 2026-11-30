package ppc_extensions

/*
 * 内置扩展适配（M5 / T5.3）。
 *
 * 对齐 Python 三个内置扩展包（balcon / blb2txt / fanqie，均为
 * package_type: python + Windows .exe 工具集成）：
 *  - balcon : Balabolka 命令行 TTS 后端（ppc.tts.v1）——Windows SAPI5
 *  - blb2txt: Balabolka 文本抽取/分章（34 种电子书格式 → txt）
 *  - fanqie : 番茄小说下载器（TUI/Server 启动器）
 *
 * 仓颉版适配策略（fallback 原则）：
 *  1. 平台在 Windows 且包内 .exe 存在 → 直接 spawn .exe 透传参数
 *     （对齐 Python runner 的子进程模型，只是宿主从 Python 换成仓颉）；
 *  2. 平台不支持（Linux/macOS）→ 不失败，返回带引导的结构化错误，
 *     由调用方决定回退路径（如 openai_http 后端 / 内置 split）；
 *  3. 三包的 manifest 校验/安装/列表/info 由 ppc_extensions 包管理器
 *     全量支持（G2 门：清单 3/3，见 ext_test.cj 黄金用例）。
 */

import std.collection.ArrayList
import std.fs.exists
import std.io.InputStream
import std.process.ProcessRedirect
import std.process.findProcess
import std.process.launch
import ppc_utils.isWindows

// ============================ 适配结果 ============================

public class BuiltinRunResult {
    public let success: Bool
    public let exitCode: Int64
    public let stdoutText: String
    public let stderrText: String
    public let fallbackReason: ?String // 平台不支持等场景的回退说明

    public init(success: Bool, exitCode: Int64, stdoutText: String, stderrText: String,
        fallbackReason!: ?String = None) {
        this.success = success
        this.exitCode = exitCode
        this.stdoutText = stdoutText
        this.stderrText = stderrText
        this.fallbackReason = fallbackReason
    }

    public static func unsupported(reason: String): BuiltinRunResult {
        BuiltinRunResult(false, -1, "", "", fallbackReason: Some(reason))
    }
}

// ============================ 内置适配器 ============================

/*
 * Windows .exe 工具适配器：spawn + 参数透传 + 输出回收。
 * Linux/macOS → 结构化回退（不抛异常，调用方走回退路径）。
 */
public class BuiltinToolAdapter {
    public let name: String        // 扩展名（balcon/blb2txt/fanqie）
    public let exeName: String     // 包内可执行文件名
    private let pkgRoot: String    // 扩展安装根目录

    public init(name: String, exeName: String, pkgRoot!: ?String = None) {
        this.name = name
        this.exeName = exeName
        match (pkgRoot) {
            case Some(p) => this.pkgRoot = p
            case None => this.pkgRoot = defaultUserExtensionsDir() + "/" + name
        }
    }

    public func packageRoot(): String {
        this.pkgRoot
    }

    // 包目录内解析可执行文件路径（Windows exe 优先，其次同名的无后缀 ELF）
    public func resolveExe(): ?String {
        let exePath = "${this.pkgRoot}/${this.exeName}"
        if (exists(exePath)) {
            return Some(exePath)
        }
        if (isWindows()) {
            return None
        }
        // Linux：允许去 .exe 后缀的本地构建
        match (this.exeName.lastIndexOf(".exe")) {
            case Some(dot) =>
                if (dot > 0) {
                    let elfPath = "${this.pkgRoot}/${this.exeName[0..dot]}"
                    if (exists(elfPath)) {
                        return Some(elfPath)
                    }
                }
            case None => ()
        }
        None
    }

    /*
     * 运行工具（参数透传）。
     * - 平台非 Windows 且无本地构建 → 结构化回退
     * - 找不到进程启动器 → 结构化回退
     */
    public func run(args: ArrayList<String>): BuiltinRunResult {
        // 1) 可执行文件解析（Windows .exe / 本地构建）
        var exePath = ""
        match (this.resolveExe()) {
            case None =>
                return BuiltinRunResult.unsupported(
                    "扩展 ${this.name} 的可执行文件(${this.exeName})在 ${this.pkgRoot} 不存在，或当前平台不支持")
            case Some(e) => exePath = e
        }
        // 2) Linux 下 .exe 无本地构建 → 结构化回退
        if (!isWindows() && exePath.endsWith(".exe")) {
            return BuiltinRunResult.unsupported(
                "当前平台无法直接运行 Windows .exe（${this.exeName}）——请在 Windows 主机安装该扩展")
        }
        // 3) spawn + 输出回收
        try {
            let proc = launch(exePath, args.toArray(),
                stdOut: ProcessRedirect.Pipe, stdErr: ProcessRedirect.Pipe)
            let outText = readAll(proc.stdOut)
            let errText = readAll(proc.stdErr)
            let code = proc.wait()
            BuiltinRunResult(code == 0, code, outText, errText)
        } catch (e: Exception) {
            BuiltinRunResult(false, -1, "", "spawn failed: ${e}")
        }
    }
}

// 进程输出整读（InputStream；UTF-8 一次聚合，避免逐字节拼接破坏多字节序列）
func readAll(stream: InputStream): String {
    let chunks = ArrayList<Array<UInt8>>()
    var total: Int64 = 0
    while (true) {
        let buf = Array<UInt8>(4096, { _ => 0u8 })
        let n = stream.read(buf)
        if (n <= 0) {
            break
        }
        let cut = Array<UInt8>(n, { i => buf[i] })
        chunks.add(cut)
        total += n
    }
    let all = Array<UInt8>(total, { _ => 0u8 })
    var pos: Int64 = 0
    for (c in chunks) {
        for (b in c) {
            all[pos] = b
            pos += 1
        }
    }
    String.fromUtf8(all)
}

// ============================ 三个内置扩展的定制适配 ============================

/*
 * balcon：TTS 后端。
 * 合成接口 run(text, voice, outFile)：Windows 下透传 balcon 参数；
 * Linux → 回退（主程序应切换 Edge TTS / openai_http 后端）。
 */
public class BalconAdapter {
    private let tool: BuiltinToolAdapter

    public init(pkgRoot!: ?String = None) {
        this.tool = BuiltinToolAdapter("balcon", "balcon.exe", pkgRoot: pkgRoot)
    }

    public func packagePath(): String {
        this.tool.packageRoot()
    }

    public func available(): Bool {
        this.tool.resolveExe().isSome() && isWindows()
    }

    public func synthesize(text: String, voice!: String = "", outFile!: String = ""): BuiltinRunResult {
        if (!isWindows()) {
            return BuiltinRunResult.unsupported(
                "balcon 后端仅支持 Windows（SAPI5）；当前平台请使用 edge/openai_http 后端")
        }
        let args = ArrayList<String>()
        if (voice.size > 0) {
            args.add("-n")
            args.add(voice)
        }
        args.add("-t")
        args.add(text)
        if (outFile.size > 0) {
            args.add("-w")
            args.add(outFile)
        }
        this.tool.run(args)
    }
}

/*
 * blb2txt：文本抽取/分章。
 * extract(inputFile, outFile)：34 种格式 → txt。
 */
public class Blb2TxtAdapter {
    private let tool: BuiltinToolAdapter

    public init(pkgRoot!: ?String = None) {
        this.tool = BuiltinToolAdapter("blb2txt", "blb2txt.exe", pkgRoot: pkgRoot)
    }

    public func packagePath(): String {
        this.tool.packageRoot()
    }

    public func extract(inputFile: String, outFile!: String = ""): BuiltinRunResult {
        let args = ArrayList<String>()
        args.add(inputFile)
        if (outFile.size > 0) {
            args.add("-o")
            args.add(outFile)
        }
        this.tool.run(args)
    }
}

/*
 * fanqie：番茄小说下载器启动器（TUI/Server 模式）。
 */
public class FanqieAdapter {
    private let tool: BuiltinToolAdapter

    public init(pkgRoot!: ?String = None) {
        this.tool = BuiltinToolAdapter("fanqie", "fanqie.exe", pkgRoot: pkgRoot)
    }

    public func packagePath(): String {
        this.tool.packageRoot()
    }

    public func launchTui(): BuiltinRunResult {
        let args = ArrayList<String>()
        this.tool.run(args)
    }

    public func launchServer(port!: Int64 = 8080): BuiltinRunResult {
        let args = ArrayList<String>()
        args.add("server")
        args.add("--port")
        args.add("${port}")
        this.tool.run(args)
    }
}

// ============================ 内置扩展注册表 ============================

public func builtinExtensionNames(): Array<String> {
    ["balcon", "blb2txt", "fanqie"]
}

// 按名取适配器（未知名返回 None）
public func builtinAdapterOf(name: String, pkgRoot!: ?String = None): ?BuiltinToolAdapter {
    match (name) {
        case "balcon" => Some(BuiltinToolAdapter("balcon", "balcon.exe", pkgRoot: pkgRoot))
        case "blb2txt" => Some(BuiltinToolAdapter("blb2txt", "blb2txt.exe", pkgRoot: pkgRoot))
        case "fanqie" => Some(BuiltinToolAdapter("fanqie", "fanqie.exe", pkgRoot: pkgRoot))
        case _ => None
    }
}
