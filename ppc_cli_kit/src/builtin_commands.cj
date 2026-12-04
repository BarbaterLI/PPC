package ppc_cli_kit

/*
 * 内置命令骨架（驱动用例）。
 * 对齐 Python: src/cli/typer_app.py 与 src/cli/commands/ 下各命令的
 * 参数定义（typer.Option / typer.Argument 逐项抄录）。
 * 命令体为 TODO 空实现（统一返回 0），实际逻辑归后续里程碑的执行器包。
 */

// 命令体 TODO 空实现：仅占位，返回成功
private func todoHandler(result: ParseResult): Int64 {
    return 0
}

// ================================ 根规格 ================================

/*
 * 根规格：统一公共开关。
 * 对齐 Python: typer_app.py 根回调 main() 的 Option 声明。
 */
public func defaultRootSpec(): CommandSpec {
    return CommandSpec(
        name: PPC_PROG_NAME,
        help: PPC_APP_HELP,
        longHelp: PPC_APP_HELP,
        isGroup: true,
        flags: [
            FlagSpec(name: "verbose", shortName: Some("v"), help: "详细输出(追加 stack trace)"),
            FlagSpec(name: "quiet", shortName: Some("q"), help: "静默模式(仅打印结果摘要与错误)"),
            FlagSpec(name: "json", help: "结构化 JSON 输出(脚本化场景)"),
            FlagSpec(name: "no-color", help: "关闭 ANSI 颜色"),
            FlagSpec(name: "no-emoji", help: "使用 ASCII 图标替代 emoji"),
            FlagSpec(name: "timestamps", help: "为人类可读日志添加时间戳前缀"),
            FlagSpec(name: "version", shortName: Some("V"), help: "显示版本信息并退出"),
            FlagSpec(name: "strict", help: "严格模式:将 warning 视作 error(空输入目录 退出码 2)", negativeName: Some("no-strict")),
            FlagSpec(name: "no-update-check", help: "跳过启动时的手动更新检查提示(PPC 绝不自动更新)")
        ]
    )
}

// ================================ 顶层命令 ================================

// help 命令（对齐 typer_app.py help_cmd；--json 为布尔开关，非带值选项）
private func helpCommandSpec(): CommandSpec {
    return CommandSpec.command(
        name: "help",
        help: "进入 PPC_NEXT 交互式帮助浏览器",
        longHelp: "列出所有命令，支持上下导航、搜索、查看详情。\n按 q 或 Ctrl+C 退出。",
        flags: [
            FlagSpec(name: "json", help: "非交互模式：输出命令索引 JSON 后退出")
        ],
        handler: todoHandler
    )
}

// webui 命令（对齐 typer_app.py webui_cmd）
private func webuiCommandSpec(): CommandSpec {
    return CommandSpec.command(
        name: "webui",
        help: "启动 WebUI（Flask + 前端静态资源）",
        longHelp: "自动构建前端（若 webui/WebUI-Vue/dist 缺失）、托管 /api/* 接口与 SPA 页面。\n兼容旧用法：ppc --webui [--host H] [--port P] [--debug] [--api-token T]。",
        flags: [
            FlagSpec(name: "debug", help: "Flask 调试模式（启用时 threaded=False）")
        ],
        options: [
            OptionSpec(name: "host", help: "监听地址（默认 127.0.0.1；监听非回环地址需配置 --api-token）", defaultValue: Some("127.0.0.1")),
            OptionSpec(name: "port", shortName: Some("p"), help: "监听端口（默认 5000）", valueName: "INTEGER", defaultValue: Some("5000")),
            OptionSpec(name: "api-token", help: "API Bearer Token（绑定非回环地址时必填，否则拒绝启动）")
        ],
        handler: todoHandler
    )
}

// convert 命令（对齐 typer_app.py convert）
private func convertCommandSpec(): CommandSpec {
    return CommandSpec.command(
        name: "convert",
        help: "批量 TTS 转换",
        longHelp: "把 input 下的 .txt 文件批量转换为 .mp3 音频,输出到 output。\n--one 时 input 必须为单文件,output 可省略(默认与输入同目录)。\n--book 在批量完成后额外装配单文件整书（内嵌章节,主流播放器可直接跳章）。\n--cast 按 cast.yml 给不同角色分配音色（多角色配音）。",
        flags: [
            FlagSpec(name: "resume", shortName: Some("r"), help: "从上次中断处继续(断点续传)"),
            FlagSpec(name: "strip-attribution", help: "剥掉「李明说道：」这类归属语，让旁白不再念它"),
            FlagSpec(name: "keep-segment-cache", help: "合并后保留本章段缓存（便于断点续传/排查；默认清理）"),
            FlagSpec(name: "recursive", shortName: Some("R"), help: "递归处理子目录,保持目录结构"),
            FlagSpec(name: "one", help: "单文件模式：单次无超时、无限重试，缺省输出与输入同目录"),
            FlagSpec(name: "book", help: "整书模式：批量完成后零解码装配单个带 ID3v2 章节标记的 <书名>.book.mp3（可跳章）"),
            FlagSpec(name: "merge-cut", help: "按角色池合并：同一角色的多句话合批成一次 TTS 请求，再按字幕时间戳切回原位（大幅减少请求数）"),
            FlagSpec(name: "subtitles", help: "同时输出 .srt 字幕（隐含开启 --merge-cut）")
        ],
        options: [
            OptionSpec(name: "voice", help: "语音模型(默认使用配置文件)"),
            OptionSpec(name: "concurrency", shortName: Some("c"), help: "并发数(默认使用配置文件)", valueName: "INTEGER"),
            OptionSpec(name: "preset", shortName: Some("p"), help: "配置预设", defaultValue: Some("balanced")),
            OptionSpec(name: "checkpoint", help: "检查点文件路径(默认: 输出目录/.ppc_checkpoint.json)"),
            OptionSpec(name: "timeout-multiplier", shortName: Some("t"), help: "超时倍率(0.5-2.0,默认使用配置文件)", valueName: "FLOAT"),
            OptionSpec(name: "timeout-mode", help: "超时模式(fixed|auto|adaptive|synthetic,默认使用配置文件)"),
            OptionSpec(name: "timeout", help: "固定超时时间(秒)，仅 timeout_mode=fixed 时生效", valueName: "INTEGER"),
            OptionSpec(name: "rate", help: "音频播放速度(如 +10%, -10%, +0%,范围 -100% 到 +100%)"),
            OptionSpec(name: "pitch", help: "音调偏移(如 +20Hz, -30Hz)；cast 中各角色的 pitch 是相对此值的偏移"),
            OptionSpec(name: "ramp-up", help: "并发预热时间(秒),从1并发逐步增加到设定并发,规避风控(如 30 表示30秒内完成预热)", valueName: "FLOAT"),
            OptionSpec(name: "tts-backend", help: "覆盖 config.yml 的 tts.anti_risk_control.backend（优先级：CLI > 配置文件 > 默认值）/ Override tts.anti_risk_control.backend (priority: CLI > config > default)", choices: Some(["auto", "builtin", "env"]), choiceCaseSensitive: false),
            OptionSpec(name: "tts-proxy", help: "覆盖 config.yml 的 tts.anti_risk_control.proxy / Override tts.anti_risk_control.proxy"),
            OptionSpec(name: "book-title", help: "整书标题（缺省用输入目录名）"),
            OptionSpec(name: "cast", help: "多角色配音 cast.yml 路径（按角色分配音色，旁白/narrator 独立；覆盖配置 tts.cast_file）"),
            OptionSpec(name: "merge-max-chars", help: "单批字数上限＝单次请求硬上限（默认 1300 字 约 4096 字节）", valueName: "INTEGER"),
            OptionSpec(name: "merge-max-bytes", help: "单批 UTF-8 字节上限（默认 4000；超过 4096 只会多开连接）", valueName: "INTEGER"),
            OptionSpec(name: "merge-max-pieces", help: "单批片段数安全阀（默认 64；字数/字节才是主约束）", valueName: "INTEGER")
        ],
        positionals: [
            PositionalSpec(name: "INPUT", help: "输入文件(--one)或输入目录", arity: PositionalArity.Required),
            PositionalSpec(name: "OUTPUT", help: "输出目录；--one 缺省时与输入同目录", arity: PositionalArity.Optional)
        ],
        handler: todoHandler
    )
}

// resume 命令（对齐 typer_app.py resume）
private func resumeCommandSpec(): CommandSpec {
    return CommandSpec.command(
        name: "resume",
        help: "从 .cache 分段重建断点续传检查点",
        longHelp: "适用于之前未启用 --resume 但中途中断的场景。\n扫描 output 下的 .cache，根据已存在的段文件和对应 input 文件生成 checkpoint，\n之后可运行 ppc convert <input> <output> --resume 继续完成转换。",
        options: [
            OptionSpec(name: "voice", help: "语音模型(默认使用配置文件)"),
            OptionSpec(name: "checkpoint", help: "检查点文件路径(默认: 输出目录/.ppc_checkpoint.json)")
        ],
        positionals: [
            PositionalSpec(name: "INPUT", help: "输入目录（含原始 .txt 文件）", arity: PositionalArity.Required),
            PositionalSpec(name: "OUTPUT", help: "输出目录（含 .cache 子目录）", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

// split 命令（对齐 typer_app.py split）
private func splitCommandSpec(): CommandSpec {
    return CommandSpec.command(
        name: "split",
        help: "章节分割",
        longHelp: "按预设或自定义规则把整本小说文本切分为若干章节,输出到 output_dir。",
        flags: [
            FlagSpec(name: "add-title-separator", help: "是否在章节名后添加等于号分隔符", negativeName: Some("no-add-title-separator")),
            FlagSpec(name: "hierarchical", shortName: Some("H"), help: "启用卷章体层级分割")
        ],
        options: [
            OptionSpec(name: "output", shortName: Some("o"), help: "输出目录（默认：<文件名>_chapters）"),
            OptionSpec(name: "preset", shortName: Some("p"), help: "章节预设", defaultValue: Some("chinese_novel")),
            OptionSpec(name: "custom-rules", shortName: Some("r"), help: "自定义规则JSON字符串或文件路径")
        ],
        positionals: [
            PositionalSpec(name: "INPUT_FILE", help: "输入文件", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

// batch 命令（对齐 typer_app.py batch）
private func batchCommandSpec(): CommandSpec {
    return CommandSpec.command(
        name: "batch",
        help: "批量归档",
        longHelp: "按批次或按卷把源目录中的 .txt 文件分批归档,支持预览模式。",
        flags: [
            FlagSpec(name: "dry-run", shortName: Some("d"), help: "预览模式"),
            FlagSpec(name: "group-by-volume", shortName: Some("g"), help: "按卷归档")
        ],
        options: [
            OptionSpec(name: "batch-size", shortName: Some("b"), help: "每批次文件数", valueName: "INTEGER")
        ],
        positionals: [
            PositionalSpec(name: "SOURCE_DIR", help: "源目录", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

// config 命令（对齐 typer_app.py config_cmd）
private func configCommandSpec(): CommandSpec {
    return CommandSpec.command(
        name: "config",
        help: "配置管理",
        longHelp: "可用操作:\n  show    - 显示当前完整配置\n  get     - 获取指定配置项的值\n  set     - 设置配置项\n  reset   - 重置为预设配置（--factory 时重写完整带注释模板）\n  export  - 导出配置到文件\n  import  - 从文件导入配置\n  init    - 初始化配置文件\n  path    - 显示配置文件路径\n  wizard  - 启动交互式配置向导",
        flags: [
            FlagSpec(name: "temp", help: "临时设置"),
            FlagSpec(name: "full", shortName: Some("f"), help: "完整配置模式(wizard 专用)"),
            FlagSpec(name: "factory", help: "出厂重置(reset 专用): 重新写入完整带注释模板")
        ],
        options: [
            OptionSpec(name: "key", shortName: Some("k"), help: "配置键"),
            OptionSpec(name: "value", shortName: Some("v"), help: "配置值"),
            OptionSpec(name: "preset", shortName: Some("p"), help: "预设"),
            OptionSpec(name: "export", shortName: Some("e"), help: "导出路径"),
            OptionSpec(name: "import", shortName: Some("i"), help: "导入路径")
        ],
        positionals: [
            PositionalSpec(name: "ACTION", help: "操作: show/get/set/reset/export/import/init/path/wizard", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

// voices 命令（对齐 typer_app.py voices_cmd）
private func voicesCommandSpec(): CommandSpec {
    return CommandSpec.command(
        name: "voices",
        help: "列出可用语音",
        longHelp: "列出 Edge TTS 服务提供的所有可用语音（联网拉取，中文优先）。\n网络不可达时回退内置常用音色表。",
        handler: todoHandler
    )
}

// bench 命令（对齐 typer_app.py bench_cmd）
private func benchCommandSpec(): CommandSpec {
    return CommandSpec.command(
        name: "bench",
        help: "性能基线: 冷启动 / 音频合并 / IO 单遍 三元组，可 --save 做前后对照",
        longHelp: "merge 基准需要 ffmpeg（生成 24kHz mono 48k 测试段），缺失时自动跳过。",
        options: [
            OptionSpec(name: "iterations", shortName: Some("n"), help: "startup 采样次数", valueName: "INTEGER", defaultValue: Some("5")),
            OptionSpec(name: "segments", help: "merge 段数", valueName: "INTEGER", defaultValue: Some("60")),
            OptionSpec(name: "files", help: "io 文件数", valueName: "INTEGER", defaultValue: Some("12")),
            OptionSpec(name: "save", help: "保存基线 JSON 到指定路径")
        ],
        positionals: [
            PositionalSpec(name: "WHICH", help: "基准项: all|startup|merge|io", arity: PositionalArity.Optional, defaultValue: Some("all"))
        ],
        handler: todoHandler
    )
}

// doctor 命令（对齐 typer_app.py doctor_cmd）
private func doctorCommandSpec(): CommandSpec {
    return CommandSpec.command(
        name: "doctor",
        help: "环境自诊断: Python/依赖/后端/ffmpeg/配置/目录/扩展 一键体检，异常项给修复提示",
        longHelp: "异常项给修复提示；--no-network 跳过网络可达性探测。",
        flags: [
            FlagSpec(name: "no-network", help: "跳过网络可达性探测")
        ],
        options: [
            OptionSpec(name: "config", shortName: Some("C"), help: "要检查的配置文件路径")
        ],
        handler: todoHandler
    )
}

// ================================ dist 组 ================================

// dist 组与子命令（对齐 typer_app.py dist_app）
private func distNodeSpec(): CommandSpec {
    return CommandSpec.command(
        name: "node",
        help: "启动 TTS 节点服务",
        longHelp: "启动一个 TTS worker 节点,接收主控的 convert 任务并执行。",
        options: [
            OptionSpec(name: "host", shortName: Some("h"), help: "节点监听地址", defaultValue: Some("0.0.0.0")),
            OptionSpec(name: "port", shortName: Some("p"), help: "节点监听端口", valueName: "INTEGER", defaultValue: Some("8000")),
            OptionSpec(name: "concurrency", shortName: Some("c"), help: "节点最大并发数", valueName: "INTEGER", defaultValue: Some("4")),
            OptionSpec(name: "config", shortName: Some("C"), help: "配置文件路径")
        ],
        handler: todoHandler
    )
}

private func distMasterSpec(): CommandSpec {
    return CommandSpec.command(
        name: "master",
        help: "启动 PPC_NEXT 分布式主控服务(仅调度/转发)",
        longHelp: "主控把 convert 任务按策略分发给已注册的 worker 节点;无 worker\n且 --local-fallback 时,在本机兜底执行。",
        flags: [
            FlagSpec(name: "local-fallback", help: "在没有 worker 时,本地兜底执行 TTS")
        ],
        options: [
            OptionSpec(name: "host", shortName: Some("h"), help: "主控监听地址", defaultValue: Some("0.0.0.0")),
            OptionSpec(name: "port", shortName: Some("p"), help: "主控监听端口", valueName: "INTEGER", defaultValue: Some("9000")),
            OptionSpec(name: "concurrency", shortName: Some("c"), help: "主控最大并发数(仅本地兜底使用)", valueName: "INTEGER", defaultValue: Some("4")),
            OptionSpec(name: "config", shortName: Some("C"), help: "配置文件路径"),
            OptionSpec(name: "add-worker", help: "注册 worker 地址,格式为 host:port 或 http://host:port,可多次传入", multiple: true)
        ],
        handler: todoHandler
    )
}

private func distStatusSpec(): CommandSpec {
    return CommandSpec.command(
        name: "status",
        help: "查看分布式系统状态",
        longHelp: "默认以单行 JSON 输出(dist status 默认脚本友好);--human 切换为人类可读表格。",
        flags: [
            FlagSpec(name: "human", help: "人类可读表格输出(默认 JSON)")
        ],
        options: [
            OptionSpec(name: "config", shortName: Some("C"), help: "配置文件路径"),
            OptionSpec(name: "export", shortName: Some("e"), help: "导出状态为 JSON"),
            OptionSpec(name: "master", shortName: Some("m"), help: "主控端点(host:port 或 http://host:port)", defaultValue: Some("http://127.0.0.1:9000"))
        ],
        handler: todoHandler
    )
}

private func distAddNodeSpec(): CommandSpec {
    return CommandSpec.command(
        name: "add-node",
        help: "添加分布式节点",
        longHelp: "把指定 host:port 注册为分布式集群的 worker 节点。",
        flags: [
            FlagSpec(name: "save", help: "是否保存到配置文件", defaultValue: true, negativeName: Some("no-save"))
        ],
        options: [
            OptionSpec(name: "concurrency", shortName: Some("c"), help: "节点最大并发数", valueName: "INTEGER", defaultValue: Some("4")),
            OptionSpec(name: "config", shortName: Some("C"), help: "配置文件路径"),
            OptionSpec(name: "master", shortName: Some("m"), help: "主控端点(host:port 或 http://host:port)", defaultValue: Some("http://127.0.0.1:9000"))
        ],
        positionals: [
            PositionalSpec(name: "HOST", help: "节点 IP 地址", arity: PositionalArity.Required),
            PositionalSpec(name: "PORT", help: "节点端口", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

private func distConvertSpec(): CommandSpec {
    return CommandSpec.command(
        name: "convert",
        help: "把 convert 任务提交到远端主控节点",
        longHelp: "等价于 ppc convert 的参数,但实际执行发生在 <master_endpoint>/api/v1/convert 端。",
        flags: [
            FlagSpec(name: "local-fallback", help: "当主控无可用 worker 时允许本地兜底", negativeName: Some("no-local-fallback"))
        ],
        options: [
            OptionSpec(name: "master", shortName: Some("m"), help: "主控端点(host:port 或 http://host:port)", defaultValue: Some("http://127.0.0.1:9000")),
            OptionSpec(name: "config", shortName: Some("C"), help: "配置文件路径"),
            OptionSpec(name: "voice", help: "语音模型(默认使用配置文件)"),
            OptionSpec(name: "rate", help: "音频播放速度"),
            OptionSpec(name: "concurrency", shortName: Some("c"), help: "并发数", valueName: "INTEGER"),
            OptionSpec(name: "timeout", help: "HTTP 请求超时(秒)", valueName: "FLOAT", defaultValue: Some("3600.0"))
        ],
        positionals: [
            PositionalSpec(name: "INPUT_DIR", help: "输入目录(与 ppc convert 一致)", arity: PositionalArity.Required),
            PositionalSpec(name: "OUTPUT_DIR", help: "输出目录(与 ppc convert 一致)", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

// ================================ ext 组 ================================

// ext 组与子命令（对齐 src/cli/commands/ext.py）
private func extInstallSpec(): CommandSpec {
    return CommandSpec.command(
        name: "install",
        help: "安装扩展包",
        longHelp: "从 .ppcext.zip 文件安装扩展到 extensions/ 目录。",
        flags: [
            FlagSpec(name: "force", shortName: Some("f"), help: "强制覆盖安装")
        ],
        positionals: [
            PositionalSpec(name: "ZIP_PATH", help: "扩展包路径（.ppcext.zip）", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

private func extUninstallSpec(): CommandSpec {
    return CommandSpec.command(
        name: "uninstall",
        help: "卸载扩展包",
        flags: [
            FlagSpec(name: "force", shortName: Some("f"), help: "强制卸载（忽略依赖警告）")
        ],
        positionals: [
            PositionalSpec(name: "NAME", help: "扩展名称", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

private func extListSpec(): CommandSpec {
    return CommandSpec.command(
        name: "list",
        help: "列出已安装的扩展包和已加载的内置扩展",
        longHelp: "默认以表格输出;--json 输出单行 JSON 数组,便于脚本消费。",
        handler: todoHandler
    )
}

private func extInfoSpec(): CommandSpec {
    return CommandSpec.command(
        name: "info",
        help: "查看扩展详细信息",
        positionals: [
            PositionalSpec(name: "NAME", help: "扩展名称", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

private func extCreateSpec(): CommandSpec {
    return CommandSpec.command(
        name: "create",
        help: "创建扩展包模板",
        longHelp: "生成扩展包脚手架文件并打包为 .ppcext.zip。",
        options: [
            OptionSpec(name: "output", shortName: Some("o"), help: "输出目录（默认当前目录）")
        ],
        positionals: [
            PositionalSpec(name: "NAME", help: "扩展名称（小写+下划线）", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

// ================================ ai 组 ================================

// ai 组与子命令（对齐 src/cli/commands/ai.py）
private func aiAssignSpec(): CommandSpec {
    return CommandSpec.command(
        name: "assign",
        help: "用 LLM 自动分配发声人并生成 cast 文件",
        longHelp: "默认写到 <工作目录>/.cache/cast.yml：.cache/ 是运行时产物目录，\n重复运行覆盖它不会伤到用户的配置；而 --save-cast 指向的文件可能是手写\n的 cast.yml，没有 --force 一律拒绝覆盖。",
        flags: [
            FlagSpec(name: "one", help: "单文件模式"),
            FlagSpec(name: "recursive", shortName: Some("R"), help: "递归处理子目录"),
            FlagSpec(name: "force", shortName: Some("f"), help: "允许覆盖 --save-cast 指定的已存在文件")
        ],
        options: [
            OptionSpec(name: "output", shortName: Some("o"), help: "工作目录（缺省：--one 时输入同目录，否则输入目录本身）"),
            OptionSpec(name: "preset", shortName: Some("p"), help: "配置预设", defaultValue: Some("balanced")),
            OptionSpec(name: "cast", help: "作为合并基线的现有 cast.yml（只读，不会被写）"),
            OptionSpec(name: "model", help: "LLM 模型名（默认读配置 tts.llm_assign.model）"),
            OptionSpec(name: "base-url", help: "OpenAI 兼容端点"),
            OptionSpec(name: "api-key", help: "API Key（默认读 PPC_LLM_API_KEY）"),
            OptionSpec(name: "main-roles", help: "主要角色→音色：JSON 串 / 文件 / '角色=音色,角色=音色'"),
            OptionSpec(name: "candidate-voices", help: "候选音色池，逗号分隔（LLM 只能从中选）"),
            OptionSpec(name: "save-cast", help: "落盘路径（缺省 <工作目录>/.cache/cast.yml）")
        ],
        positionals: [
            PositionalSpec(name: "INPUT", help: "输入 .txt 文件（配合 --one）或输入目录", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

private func aiAnnotateSpec(): CommandSpec {
    return CommandSpec.command(
        name: "annotate",
        help: "用 LLM 逐引号标注说话人",
        longHelp: "结果按「章节正文 + 角色表」指纹缓存；失败整章回退正则匹配器，不阻断后续合成。",
        flags: [
            FlagSpec(name: "one", help: "单文件模式"),
            FlagSpec(name: "recursive", shortName: Some("R"), help: "递归处理子目录"),
            FlagSpec(name: "preview", help: "输出 <章节>.annotated.txt 供人工校对；关闭则只预热缓存", defaultValue: true, negativeName: Some("no-preview"))
        ],
        options: [
            OptionSpec(name: "output", shortName: Some("o"), help: "工作目录（预览文件写在这里）"),
            OptionSpec(name: "preset", shortName: Some("p"), help: "配置预设", defaultValue: Some("balanced")),
            OptionSpec(name: "cast", help: "cast.yml 路径（覆盖配置 tts.cast_file）"),
            OptionSpec(name: "model", help: "标注用模型名（默认读配置 tts.annotate.model）"),
            OptionSpec(name: "base-url", help: "标注端点（OpenAI 兼容）"),
            OptionSpec(name: "api-key", help: "标注 API Key（默认读 PPC_LLM_API_KEY）"),
            OptionSpec(name: "max-calls", help: "本次 LLM 请求预算上限（0=不限），覆盖配置 tts.annotate.max_calls", valueName: "INTEGER")
        ],
        positionals: [
            PositionalSpec(name: "INPUT", help: "输入 .txt 文件（配合 --one）或输入目录", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

private func aiDoctorSpec(): CommandSpec {
    return CommandSpec.command(
        name: "doctor",
        help: "检查 AI 功能的可用性：依赖、Key、端点、缓存目录",
        longHelp: "默认不联网：只做本地检查，避免为了看配置而先付一次请求。",
        flags: [
            FlagSpec(name: "network", help: "额外发一次最小请求验证端点连通性")
        ],
        handler: todoHandler
    )
}

private func aiDiscoverSpec(): CommandSpec {
    return CommandSpec.command(
        name: "discover",
        help: "从正文里宽松召回「可能的角色名」，生成 cast 草案（纯本地，不调模型）",
        longHelp: "只是候选：名字与音色仍需人工确认。召回只认「紧邻言说/动作动词」或\n「被点名」的名字，纯叙述里出现的临时角色不会进入候选。",
        flags: [
            FlagSpec(name: "one", help: "单文件模式"),
            FlagSpec(name: "recursive", shortName: Some("R"), help: "递归处理子目录")
        ],
        options: [
            OptionSpec(name: "output", shortName: Some("o"), help: "工作目录（草案写到 <工作目录>/.cache/cast.draft.yml）"),
            OptionSpec(name: "min-count", help: "候选最少出现次数", valueName: "INTEGER", defaultValue: Some("1")),
            OptionSpec(name: "min-chapters", help: "候选最少跨章节数", valueName: "INTEGER", defaultValue: Some("1")),
            OptionSpec(name: "top", help: "草案里列出多少个候选", valueName: "INTEGER", defaultValue: Some("40")),
            OptionSpec(name: "max-input-tokens", help: "单次请求的上下文 token 预算（决定每条候选能带多少原文）", valueName: "INTEGER", defaultValue: Some("60000")),
            OptionSpec(name: "max-output-tokens", help: "单次请求的输出 token 预算（决定每批处理多少条）", valueName: "INTEGER", defaultValue: Some("8000")),
            OptionSpec(name: "context-chars", help: "显式覆盖上下文字数；0=由 token 预算推导", valueName: "INTEGER", defaultValue: Some("0"))
        ],
        positionals: [
            PositionalSpec(name: "INPUT", help: "输入 .txt 文件（配合 --one）或章节目录", arity: PositionalArity.Required)
        ],
        handler: todoHandler
    )
}

// ================================ 组装 ================================

/*
 * 组装 PPC_NEXT 完整命令注册表。
 * 对齐 Python: typer_app.py 的命令树（含 dist/distributed 别名、ext、ai）。
 */
public func buildPpcRegistry(): CommandRegistry {
    let reg = CommandRegistry(root: defaultRootSpec())
    // 顶层命令
    reg.register(spec: helpCommandSpec())
    reg.register(spec: webuiCommandSpec())
    reg.register(spec: convertCommandSpec())
    reg.register(spec: resumeCommandSpec())
    reg.register(spec: splitCommandSpec())
    reg.register(spec: batchCommandSpec())
    reg.register(spec: configCommandSpec())
    reg.register(spec: voicesCommandSpec())
    reg.register(spec: benchCommandSpec())
    reg.register(spec: doctorCommandSpec())
    // 分布式组（dist），distributed 为隐藏别名
    reg.register(spec: CommandSpec.group(name: "dist", help: "分布式节点管理"))
    reg.register(parent: "dist", spec: distNodeSpec())
    reg.register(parent: "dist", spec: distMasterSpec())
    reg.register(parent: "dist", spec: distStatusSpec())
    reg.register(parent: "dist", spec: distAddNodeSpec())
    reg.register(parent: "dist", spec: distConvertSpec())
    reg.registerAlias(alias: "distributed", target: "dist")
    // AI 组（ai）—— 对齐 Python: ai 先于 ext 注册（typer_app.py 715-719）
    reg.register(spec: CommandSpec.group(name: "ai", help: "AI 辅助：发声人分配（assign）/ 说话人标注（annotate）/ 自检（doctor）/ 候选发现（discover）"))
    reg.register(parent: "ai", spec: aiAssignSpec())
    reg.register(parent: "ai", spec: aiAnnotateSpec())
    reg.register(parent: "ai", spec: aiDoctorSpec())
    reg.register(parent: "ai", spec: aiDiscoverSpec())
    // 扩展包组（ext）
    reg.register(spec: CommandSpec.group(name: "ext", help: "扩展包管理（安装/卸载/列表/信息/创建）"))
    reg.register(parent: "ext", spec: extInstallSpec())
    reg.register(parent: "ext", spec: extUninstallSpec())
    reg.register(parent: "ext", spec: extListSpec())
    reg.register(parent: "ext", spec: extInfoSpec())
    reg.register(parent: "ext", spec: extCreateSpec())
    return reg
}
