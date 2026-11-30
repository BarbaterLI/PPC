package ppc_cli_kit

import std.collection.ArrayList

/*
 * 品牌资产与版本署名。
 * 对齐 Python: src/version.py::__version__、src/cli/branding.py::BrandAssets、
 * src/cli/version_info.py::version_info_dict / print_version_plain。
 */

// 版本号单一来源（对齐 Python: src/version.py）
public const PPC_VERSION: String = "12.0.1"

// 可执行名（usage 行前缀）
public const PPC_PROG_NAME: String = "ppc"

// 根帮助一句话描述（对齐 typer_app.py 根 Typer help）
public const PPC_APP_HELP: String = "PPC_NEXT - BarbaterLI项目开发组 (BLY Team) - 终极文本转语音工具"

// 品牌标语（对齐 BrandAssets.TAGLINE）
public const PPC_TAGLINE: String = "Ultimate Text-to-Speech Tool"

// 版权声明（对齐 BrandAssets.COPYRIGHT；U+00A9 非 emoji）
public const PPC_COPYRIGHT: String = "© 2026 BLY Team. All rights reserved."

// 仓库地址（对齐 version_info_dict 的 repository 默认值）
public const PPC_REPOSITORY: String = "https://github.com/BarbaterLI/PPC"

// ASCII 标识（对齐 BrandAssets.LOGO_ASCII，方块字符非 emoji；仓颉 Array 不能作 const，改为函数返回）
public func ppcLogoLines(): Array<String> {
    return [
    "██████╗ ██████╗  ██████╗     ██╗ ██████╗",
    "██╔══██╗██╔══██╗██╔════╝    ███║██╔═████╗",
    "██████╔╝██████╔╝██║         ╚██║██║██╔██║",
    "██╔═══╝ ██╔═══╝ ██║          ██║████╔╝██║",
    "██║     ██║     ╚██████╗     ██║╚██████╔╝",
    "╚═╝     ╚═╝      ╚═════╝     ╚═╝ ╚═════╝"
    ]
}

/*
 * 版本卡片首行（对齐 Python print_version_plain 的 "PPC_NEXT v{version}"）。
 */
public func versionHeadline(): String {
    return "PPC_NEXT v" + PPC_VERSION
}

/*
 * 按字符数右侧补空格（对齐 Python f"{label:<9}" 以字符为单位的填充语义；
 * 注意仓颉 String.padEnd 按字节宽度填充，中文标签需改用本函数）。
 */
public func padByCharCount(s: String, totalChars: Int64): String {
    let runes = s.toRuneArray()
    if (runes.size >= totalChars) {
        return s
    }
    var sb = StringBuilder()
    sb.append(s)
    var i = runes.size
    while (i < totalChars) {
        sb.append(" ")
        i += 1
    }
    return sb.toString()
}

/*
 * 纯文本版本卡片（对齐 Python: src/cli/version_info.py::print_version_plain）。
 *
 * 参数缺省值与 Python version_info_dict 的缺省一致：
 * commit 取环境变量 PPC_COMMIT（默认 "-"），仓库取 PPC_REPOSITORY 常量；
 * python/edge-tts/rich 为 Python 生态特有字段，仓颉侧固定为 "-"。
 */
public func versionCardLines(commit!: String = "-", pythonVer!: String = "-", platformName!: String = "-", edgeTtsVer!: String = "-", richVer!: String = "-", repository!: String = PPC_REPOSITORY): Array<String> {
    let pairs: Array<(String, String)> = [
        ("版本", PPC_VERSION),
        ("Commit", commit),
        ("Python", pythonVer),
        ("平台", platformName),
        ("edge-tts", edgeTtsVer),
        ("rich", richVer),
        ("仓库", repository)
    ]
    var lines = ArrayList<String>()
    lines.add(versionHeadline())
    for ((label, value) in pairs) {
        lines.add(padByCharCount(label, 9) + " " + value)
    }
    return lines.toArray()
}

/*
 * 品牌横幅（对齐 Python: src/cli/branding.py::BrandingMixin.show_banner 的纯文本版）。
 */
public func bannerLines(): Array<String> {
    var lines = ArrayList<String>()
    for (row in ppcLogoLines()) {
        lines.add(row)
    }
    lines.add("")
    lines.add("  版本 " + PPC_VERSION + "  |  " + PPC_TAGLINE)
    lines.add("")
    lines.add("  " + PPC_COPYRIGHT)
    lines.add("")
    return lines.toArray()
}

/*
 * 无子命令时的欢迎页（对齐 Python: branding.py::show_welcome 的 WelcomeLayout）。
 * 提示文案逐字对齐 Python 源码。
 */
public func welcomeLines(): Array<String> {
    let entries: Array<(String, String)> = [
        ("ppc convert", "转换文本为语音"),
        ("ppc batch", "批量处理文件"),
        ("ppc config", "配置设置"),
        ("ppc --help", "查看帮助信息")
    ]
    let tips: Array<String> = [
        "使用 ppc convert -i input.txt 快速转换单个文件",
        "使用 ppc config wizard 进行交互式配置",
        "使用 ppc --verbose 获取详细输出信息"
    ]
    var lines = ArrayList<String>()
    lines.add(versionHeadline() + " - " + PPC_TAGLINE)
    lines.add("")
    lines.add("快速开始:")
    for ((cmd, desc) in entries) {
        lines.add("  " + padByCharCount(cmd, 14) + desc)
    }
    lines.add("")
    lines.add("提示:")
    for (tip in tips) {
        lines.add("  " + tip)
    }
    return lines.toArray()
}
