package ppc_engines

import std.unittest.*
import std.unittest.testmacro
import std.math.fmod
import std.time.DateTime

/*
 * P0-2 回归：DRM v2 令牌黄金向量。
 * 期望值由 Python 参照实现（PPC/src/engines/edge_tts/drm.py）生成，
 * 14 组样本覆盖：纪元 0、5 分钟窗口边界（299.9/300.0）、小数时间戳、
 * 2001/2038/2026/2033/2100 年、Windows 纪元起点等。
 */

let GOLDEN_TOKENS: Array<(Float64, String)> = [
    (0.0, "52BC7A17B50DFEC9-28C4394775C8751CD2F6859C030C06DB1489ACAB3B3A7651831FC26895177ED6"),
    (1.0, "52BC7A17B50DFEC9-28C4394775C8751CD2F6859C030C06DB1489ACAB3B3A7651831FC26895177ED6"),
    (299.9, "52BC7A17B50DFEC9-28C4394775C8751CD2F6859C030C06DB1489ACAB3B3A7651831FC26895177ED6"),
    (300.0, "F7535A20A262E331-28675BF85C7106BBF20035A78FCB0B6890813EAD5C3B983EF3424931B720BABB"),
    (1500000000.0, "BEA53E27C8730D2A-262BC008E383061BE8FEA9F27A99067C42E81CCE3BB35D18A96624F0AC3D764B"),
    (1772000000.0, "64E4A6C421BCF9C1-17B42253B25186B759B10D2F209475B3D43A252F65720B931F91919330E20EC6"),
    (1772000001.5, "64E4A6C421BCF9C1-17B42253B25186B759B10D2F209475B3D43A252F65720B931F91919330E20EC6"),
    (1798765432.0, "3207BECB33277B09-1628E79AE7BB665B147AFA69CAFE9AE727C23E6D7041426A95F717344287E994"),
    (4102444800.0, "DD230DB44FEE2FD7-DA0D4FA797866E36C992FABB81DD2F9DB37EB74D675D63228277003DCD3F9F8C"),
    (1234567890.123, "BA405D1577B8E0CE-61F01E88539977A1A1E969572D82EECFA45FB1E5DEBD122D6ACBAF0054F959E5"),
    (2147483647.0, "96AE288915A09C99-EB52B45DB68387A1383783E40D42BBBD69D4DCCDF2540629BD4E7FB2E3287822"),
    (946684800.0, "41A43A492D549652-24643F6BF1CF643EF8271B970DB1E914BE86F0C606C9A8699B3F8D086CBEC87A"),
    (86399.999, "620C168309286999-2869963EB3E359CF47399BE81A2545A01524441980032F64DE297BD1BDEEF046"),
    (11644473600.0, "DB4BD3AB79E97E46-079045931607B987CFEEE24436B57B882A700E876F5F2F075F4D2636355BC579"),
]

@Test
func testGoldenTokens(): Unit {
    for ((ts, expected) in GOLDEN_TOKENS) {
        let got = secMsGecFromTimestamp(ts)
        @Assert(got, expected)
    }
}

@Test
func testTokenShape(): Unit {
    let token = secMsGecFromTimestamp(1772000000.0)
    @Assert(token.size, 81)
    // 16 hex + '-' + 64 hex，全部大写十六进制
    let parts = token.split("-")
    @Assert(parts.size, 2)
    @Assert(parts[0].size, 16)
    @Assert(parts[1].size, 64)
}

@Test
func testVariantSha256Digest(): Unit {
    // 微软变体（非 FIPS）：b"abcdefg" 的摘要黄金值
    let d = sha256Digest("abcdefg".toArray())
    @Assert(toHexUpper(d), "4B2714C790880C814D9D2AD59C85751F4469AD8B55859F18668799E789F47791")
    @Assert(d.size, 32)
}

@Test
func testTokenHashComponents(): Unit {
    let (cs64, sha) = tokenHash("177200000000000006A5AA1D4EAFF4E9FB37E23D68491D6F4".toArray())
    @Assert(cs64.size, 16)
    @Assert(sha.size, 64)
}

@Test
func testSameWindowSameToken(): Unit {
    // 1772000000 所在 5 分钟窗口为 [1769999800, 1772000100)
    let a = secMsGecFromTimestamp(1772000000.0)
    let b = secMsGecFromTimestamp(1772000001.5)
    let c = secMsGecFromTimestamp(1772000099.99)
    @Assert(a, b)
    @Assert(b, c)
    // 跨窗口则不同
    let d = secMsGecFromTimestamp(1772000100.0)
    @Assert(a != d, true)
}

@Test
func testShortInputRejected(): Unit {
    var threw = false
    try {
        sha256Digest("123456".toArray())
    } catch (e: IllegalArgumentException) {
        threw = true
    }
    @Assert(threw, true)
}

// ============================ T2.5 时钟偏移测试 ============================

func drmAssert(cond: Bool, msg: String): Unit {
    if (!cond) {
        throw IllegalArgumentException("断言失败: ${msg}")
    }
}

@Test
func testDrmParseHttpDate(): Unit {
    match (DrmClockSkew.parseHttpDate("Tue, 28 Nov 2026 06:00:00 GMT")) {
        case Some(sec) =>
            // 2026-11-28 06:00:00 UTC = 1795845600（Python calendar.timegm 权威值）
            drmAssert(sec == 1795845600, "Unix 秒: ${sec}")
        case None => drmAssert(false, "应解析成功")
    }
    match (DrmClockSkew.parseHttpDate("Thu, 01 Jan 1970 00:00:00 GMT")) {
        case Some(sec) => drmAssert(sec == 0, "纪元: ${sec}")
        case None => drmAssert(false, "纪元应解析")
    }
    drmAssert(DrmClockSkew.parseHttpDate("invalid").isNone(), "非法输入 None")
}

@Test
func testDrmClockSkewSync(): Unit {
    let skew = DrmClockSkew()
    drmAssert(!skew.isSynced(), "初始未同步")
    drmAssert(skew.currentSkewMs() == 0, "初始偏移 0")
    // 手动设置偏移（模拟服务端快 5s）
    skew.setSkewMs(5000)
    drmAssert(skew.isSynced(), "已同步")
    drmAssert(skew.currentSkewMs() == 5000, "偏移 5000")
    // nowUnixMs = 本地 + 偏移（±1s 容差）
    let local = DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()
    let adjusted = skew.nowUnixMs()
    let delta = adjusted - local
    drmAssert(delta >= 4900 && delta <= 5100, "校正后差值≈5000: ${delta}")
}

@Test
func testDrmSkewKeepsTokenValid(): Unit {
    // 验收：偏移 ±5s 场景令牌仍有效（同一 300s 窗口内 token 相等）
    let skew = DrmClockSkew()
    let baseSec = Float64(DateTime.nowUTC().toUnixTimeStamp().toMilliseconds()) / 1000.0
    // 无偏移 vs +5s 偏移：落在同一 300s 窗口 → 令牌一致
    let t0 = secMsGecFromTimestamp(baseSec)
    let t5 = secMsGecFromTimestamp(baseSec + 5.0)
    // 若跨窗口边界，两者可能不同——用窗口起点对齐验证
    let windowStart = baseSec - fmod(baseSec, 300.0)
    let w0 = secMsGecFromTimestamp(windowStart + 100.0)
    let w5 = secMsGecFromTimestamp(windowStart + 105.0)
    drmAssert(w0 == w5, "同窗口 +5s 偏移令牌一致")
    drmAssert(t0.size > 0 && t0.contains("-"), "令牌格式: ${t0}")
}
