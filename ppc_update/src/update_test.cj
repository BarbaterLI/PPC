package ppc_update

/*
 * ppc_update 单元测试：tag 解析/比较、JSON 提取、缓存读写、跳过判定、提示渲染。
 * 网络层（fetchLatestCjRelease）不在此测试（CI 环境网络策略不定）。
 */

import std.unittest.*
import std.unittest.testmacro
import std.fs.File
import std.fs.removeIfExists
import std.fs.Directory
import std.fs.exists
import ppc_utils.joinPath
import ppc_cli_kit.PPC_VERSION

let SAMPLE_RELEASES = """
[
  {"tag_name":"v12.0.1-cj-pre2","html_url":"https://github.com/BarbaterLI/PPC/releases/tag/v12.0.1-cj-pre2","prerelease":true,"published_at":"2026-12-04T00:00:00Z"},
  {"tag_name":"v12.0.1","html_url":"https://github.com/BarbaterLI/PPC/releases/tag/v12.0.1","prerelease":false,"published_at":"2026-11-01T00:00:00Z"},
  {"tag_name":"v10.1.0","html_url":"https://github.com/BarbaterLI/PPC/releases/tag/v10.1.0","prerelease":false,"published_at":"2026-01-01T00:00:00Z"}
]
"""

@Test
func testParseCjTagPre() {
    match (parseCjTag("v12.0.1-cj-pre2")) {
        case Some(k) => @Assert(k.preNum, 2)
        case None => @Assert(false, true)
    }
}

@Test
func testParseCjTagFinal() {
    match (parseCjTag("v12.1.0-cj")) {
        case Some(k) => @Assert(k.isFinal, true)
        case None => @Assert(false, true)
    }
}

@Test
func testParseRejectPythonTag() {
    // Python 线 tag（无 -cj）不参与仓颉线
    match (parseCjTag("v12.0.1")) {
        case Some(_) => @Assert(false, true)
        case None => @Assert(true, true)
    }
}

@Test
func testParseRejectGarbage() {
    @Assert(parseCjTag("garbage").isNone(), true)
    @Assert(parseCjTag("v12-cj").isNone(), true)
    @Assert(parseCjTag("v12.0.1-cj-beta").isNone(), true)
}

@Test
func testCompareOrdering() {
    @Assert(compareCjTags("v12.0.1-cj-pre1", "v12.0.1-cj-pre2") < 0, true)
    @Assert(compareCjTags("v12.0.1-cj-pre2", "v12.0.1-cj-pre1") > 0, true)
    @Assert(compareCjTags("v12.0.1-cj-pre1", "v12.0.1-cj-pre1") == 0, true)
    // 正式版 > 同号预发布
    @Assert(compareCjTags("v12.0.1-cj", "v12.0.1-cj-pre9") > 0, true)
    @Assert(compareCjTags("v12.0.1-cj-pre9", "v12.0.1-cj") < 0, true)
    // 版本号优先于预发布序号
    @Assert(compareCjTags("v12.0.2-cj-pre1", "v12.0.1-cj-pre9") > 0, true)
    @Assert(compareCjTags("v13.0.0-cj-pre1", "v12.9.9-cj") > 0, true)
}

@Test
func testIsNewerTag() {
    @Assert(isNewerTag("v12.0.1-cj-pre2", "v12.0.1-cj-pre1"), true)
    @Assert(isNewerTag("v12.0.1-cj-pre1", "v12.0.1-cj-pre2"), false)
    @Assert(isNewerTag("v12.0.1-cj-pre2", "v12.0.1-cj-pre2"), false)
}

@Test
func testLatestCjFromJson() {
    match (latestCjReleaseFromJson(SAMPLE_RELEASES)) {
        case Some(r) =>
            @Assert(r.tag, "v12.0.1-cj-pre2")
            @Assert(r.prerelease, true)
        case None => @Assert(false, true)
    }
}

@Test
func testLatestCjFromJsonEmpty() {
    @Assert(latestCjReleaseFromJson("[]").isNone(), true)
    @Assert(latestCjReleaseFromJson("not json").isNone(), true)
    // 全部为 Python 线 release 时 → None
    let pyOnly = "[{\"tag_name\":\"v12.0.1\",\"html_url\":\"https://x\",\"prerelease\":false}]"
    @Assert(latestCjReleaseFromJson(pyOnly).isNone(), true)
}

@Test
func testCacheRoundTrip() {
    let dir = "./.test-update-tmp"
    if (!exists(dir)) {
        Directory.create(dir, recursive: true)
    }
    let p = joinPath(dir, "uc.json")
    let _ = removeIfExists(p)
    // 无文件 → 空缓存
    let c0 = readUpdateCache(path: p)
    @Assert(c0.lastCheckMs, 0)
    @Assert(c0.latestTag, "")
    // 写后读
    let c1 = UpdateCache(1000, "v12.0.1-cj-pre2", "https://x", "")
    writeUpdateCache(c1, path: p)
    let c2 = readUpdateCache(path: p)
    @Assert(c2.lastCheckMs, 1000)
    @Assert(c2.latestTag, "v12.0.1-cj-pre2")
    @Assert(c2.latestUrl, "https://x")
    @Assert(c2.notifiedTag, "")
    // 更新 notifiedTag 再读
    var c3 = c1
    c3.notifiedTag = "v12.0.1-cj-pre2"
    writeUpdateCache(c3, path: p)
    let c4 = readUpdateCache(path: p)
    @Assert(c4.notifiedTag, "v12.0.1-cj-pre2")
    let _ = removeIfExists(p)
    let _ = removeIfExists(dir)
}

@Test
func testShouldCheckNow() {
    let now = Int64(1796000000000)
    @Assert(shouldCheckNow(UpdateCache(0, "", "", ""), nowMs: now), true)                        // 从未检查
    @Assert(shouldCheckNow(UpdateCache(now - 1000, "", "", ""), nowMs: now), false)              // 1s 前
    @Assert(shouldCheckNow(UpdateCache(now - 24 * 3600 * 1000, "", "", ""), nowMs: now), true)   // 恰好 24h
}

@Test
func testShouldSkip() {
    let noArgs = Array<String>(0, { _ => "" })
    @Assert(shouldSkipUpdateCheck(noArgs, false, envValue: None), false)
    @Assert(shouldSkipUpdateCheck(noArgs, true, envValue: None), true)          // --json 模式
    let withFlag = ["--no-update-check"]
    @Assert(shouldSkipUpdateCheck(withFlag, false, envValue: None), true)
    let poc = ["p0-1"]
    @Assert(shouldSkipUpdateCheck(poc, false, envValue: None), true)
    @Assert(shouldSkipUpdateCheck(noArgs, false, envValue: Some("1")), true)
    @Assert(shouldSkipUpdateCheck(noArgs, false, envValue: Some("true")), true)
    @Assert(shouldSkipUpdateCheck(noArgs, false, envValue: Some("0")), false)
}

@Test
func testRenderNotice() {
    let r = ReleaseInfo("v12.0.1-cj-pre9", "https://github.com/BarbaterLI/PPC/releases/tag/v12.0.1-cj-pre9", true, "")
    let lines = renderUpdateNotice(r, "v12.0.1-cj-pre2")
    @Assert(lines.size >= 8, true)
    var joined = ""
    for (l in lines) {
        joined += l + "\n"
    }
    @Assert(joined.contains("v12.0.1-cj-pre9"), true)
    @Assert(joined.contains("手动"), true)
    @Assert(joined.contains("sha256sum"), true)
    @Assert(joined.contains(NO_UPDATE_CHECK_FLAG), true)
}

@Test
func testLocalTagConsistency() {
    // PPC_CJ_TAG 必须以 "v" + PPC_VERSION + "-cj" 开头（防止两处版本漂移）
    @Assert(PPC_CJ_TAG.startsWith("v"), true)
    let verPart = subStr(PPC_CJ_TAG, 1)
    let nums = verPart.split("-")[0]
    @Assert(nums, PPC_VERSION)
    @Assert(PPC_CJ_TAG.contains("-cj"), true)
}
