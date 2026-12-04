package ppc_update

/*
 * 手动更新检查 —— 提示渲染与主入口。
 *
 * 主入口 maybeUpdateNotice(args)：
 *   1. 跳过条件（返回空）：--json 模式 / --no-update-check / 环境变量 PPC_NO_UPDATE_CHECK=1
 *      / p0-1 等内部命令 / 距上次检查不足 24h 且缓存已提示过该版本；
 *   2. 需要时向 GitHub Releases API 查询（硬超时 4s，失败静默）；
 *   3. 远端更新时返回提示文本（含手动升级指引），由 main 在命令输出后打印。
 *
 * 注意：本模块绝不下载、不写安装目录、不执行任何更新动作——只提示。
 */

import std.collection.ArrayList
import std.env.getVariable
import ppc_cli_kit.PPC_VERSION
import ppc_cli_kit.PPC_REPOSITORY

/// 当前 cj 线发布 tag（发版时与 git tag 同步修改；一致性由测试保证）
public const PPC_CJ_TAG: String = "v12.0.1-cj-pre2"

/// 跳过检查的全局 flag
public const NO_UPDATE_CHECK_FLAG: String = "--no-update-check"

/// 跳过检查的环境变量（"1"/"true" 均生效）
public const NO_UPDATE_CHECK_ENV: String = "PPC_NO_UPDATE_CHECK"

/// 内部/工具子命令（不提示）
let SKIP_PREFIXES = ["p0-1"]

/// 判断本次运行是否应跳过更新检查（纯函数，便于测试）
public func shouldSkipUpdateCheck(args: Array<String>, jsonMode: Bool, envValue!: ?String = getVariable(NO_UPDATE_CHECK_ENV)): Bool {
    if (jsonMode) {
        return true
    }
    for (a in args) {
        if (a == NO_UPDATE_CHECK_FLAG) {
            return true
        }
        if (SKIP_PREFIXES.contains(a)) {
            return true
        }
    }
    match (envValue) {
        case Some(v) =>
            if (v == "1" || v == "true" || v == "TRUE" || v == "True") {
                return true
            }
        case None => ()
    }
    return false
}

/// 手动升级指引（两层体验：通知 + 指引）
public func renderUpdateNotice(remote: ReleaseInfo, localTag: String): Array<String> {
    let lines = ArrayList<String>()
    lines.add("┌─ 更新提示 ────────────────────────────────────────────")
    var preMark = ""
    if (remote.prerelease) {
        preMark = "（预发布）"
    }
    lines.add("│  当前版本 ${localTag}  →  最新版本 ${remote.tag}${preMark}")
    lines.add("│")
    lines.add("│  PPC 不会自动下载或安装任何内容，请手动升级：")
    lines.add("│    1. 打开发布页: ${remote.url}")
    lines.add("│    2. 下载附件 ppc-cangjie-${remote.tag}-linux-x64.zip")
    lines.add("│    3. 校验完整性: 对照发布页 SHA256SUMS.txt（sha256sum <zip>）")
    lines.add("│    4. 解压到新目录后替换旧安装目录（自包含包，无需仓颉 SDK）")
    lines.add("│")
    lines.add("│  本提示每个版本仅显示一次；${NO_UPDATE_CHECK_FLAG} 或 ${NO_UPDATE_CHECK_ENV}=1 可关闭")
    lines.add("└──────────────────────────────────────────────────────")
    return Array<String>(lines.size, { i => lines[i] })
}

/*
 * 主入口：返回需要打印的提示行（空数组 = 无需提示）。
 * 网络异常静默返回空，绝不影响命令执行。
 */
public func maybeUpdateNotice(args: Array<String>, jsonMode: Bool): Array<String> {
    if (shouldSkipUpdateCheck(args, jsonMode)) {
        return Array<String>(0, { _ => "" })
    }
    var cache = readUpdateCache()
    var remote: ?ReleaseInfo = None

    if (shouldCheckNow(cache)) {
        // 节流窗口外：做一次网络检查（硬超时 4s）
        remote = fetchLatestCjRelease()
        match (remote) {
            case Some(r) =>
                cache.lastCheckMs = nowMs()
                cache.latestTag = r.tag
                cache.latestUrl = r.url
            case None =>
                // 网络失败：只刷新时间戳，避免每次命令都重试
                cache.lastCheckMs = nowMs()
        }
    } else {
        // 节流窗口内：用缓存构造
        if (cache.latestTag != "" && cache.latestUrl != "") {
            remote = Some(ReleaseInfo(cache.latestTag, cache.latestUrl, true, ""))
        }
    }

    match (remote) {
        case Some(r) =>
            if (isNewerTag(r.tag, PPC_CJ_TAG) && cache.notifiedTag != r.tag) {
                cache.notifiedTag = r.tag
                writeUpdateCache(cache)
                return renderUpdateNotice(r, PPC_CJ_TAG)
            }
            writeUpdateCache(cache)
            return Array<String>(0, { _ => "" })
        case None =>
            writeUpdateCache(cache)
            return Array<String>(0, { _ => "" })
    }
}
