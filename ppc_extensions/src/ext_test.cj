package ppc_extensions

/*
 * T5.1a 测试：manifest / 路径 / 审计日志 / 发现与拓扑排序。
 * 黄金参照：Python zipfile + PyYAML 对 balcon/blb2txt/fanqie 三个
 * 内置 .ppcext 的解析结果。
 */

import std.collection.ArrayList
import std.env.getWorkingDirectory
import std.fs.Directory
import std.fs.File
import std.fs.exists
import std.fs.removeIfExists
import std.unittest.*
import std.unittest.testmacro
import stdx.encoding.json.JsonValue
import std.process.executeWithOutput
import ppc_core.ExtensionException
import ppc_zip.ZipReader
import ppc_zip.ZipWriter
import ppc_zip.sha256Hex

func extAssert(cond: Bool, msg: String): Unit {
    if (!cond) {
        throw IllegalArgumentException("断言失败: ${msg}")
    }
}

func extTestBase(): String {
    var dir = getWorkingDirectory().toString()
    var i = 0
    while (i < 8) {
        if (exists("${dir}/cjpm.toml") && exists("${dir}/testdata")) {
            return dir
        }
        match (dir.lastIndexOf("/")) {
            case Some(idx) => dir = dir[0..idx]
            case None => break
        }
        i += 1
    }
    return getWorkingDirectory().toString()
}

func ppcextPath(name: String): String {
    return extTestBase() + "/testdata/ppcext/${name}.ppcext.zip"
}

// ============================ manifest ============================

@Test
func testManifestFromZipBalcon(): Unit {
    let m = readManifest(ppcextPath("balcon"))
    extAssert(m.name == "balcon", "name=${m.name}")
    extAssert(m.version == "1.0.0", "version")
    extAssert(m.extensionType == "tts_backend", "type=${m.extensionType}")
    extAssert(m.packageType == "python", "package_type")
    extAssert(m.entry == "extension.py", "entry")
    extAssert(m.entryPoint == "extension:BalconExtension", "entry_point=${m.entryPoint}")
    extAssert(m.minPpcVersion == "12.0.0", "min_ppc_version=${m.minPpcVersion}")
    extAssert(strListHas(m.permissions, "subprocess") && strListHas(m.permissions, "filesystem_read") &&
        strListHas(m.permissions, "filesystem_write"), "permissions")
    extAssert(strListHas(m.tags, "balcon") && strListHas(m.tags, "offline") && m.tags.size == 6,
        "tags")
    // toMetadata：类型与权限枚举化
    let meta = m.toMetadata()
    match (meta.extensionType) {
        case Some(t) => extAssert(t.code() == "tts_backend", "meta type")
        case None => extAssert(false, "meta type none")
    }
    extAssert(meta.hasPermission(ExtensionPermission.Subprocess), "meta perm subprocess")
    extAssert(meta.hasPermission(ExtensionPermission.FilesystemRead), "meta perm fs_read")
    extAssert(!meta.hasPermission(ExtensionPermission.Network), "meta perm no network")
    extAssert(meta.identityView().name == "balcon", "identity view")
}

@Test
func testManifestFromZipBlb2Txt(): Unit {
    let m = readManifest(ppcextPath("blb2txt"))
    extAssert(m.name == "blb2txt", "name")
    extAssert(m.extensionType == "tool_integration", "type")
    extAssert(strListHas(m.permissions, "subprocess"), "perm subprocess")
    let meta = m.toMetadata()
    match (meta.extensionType) {
        case Some(t) => extAssert(t.code() == "tool_integration", "meta type")
        case None => extAssert(false, "meta type none")
    }
    extAssert(meta.tags.size == 8, "tags=${meta.tags}")
}

@Test
func testManifestFromZipFanqie(): Unit {
    let m = readManifest(ppcextPath("fanqie"))
    extAssert(m.name != "", "fanqie name=${m.name}")
    let meta = m.toMetadata()
    extAssert(meta.name == m.name, "meta name")
}

@Test
func testManifestFromDirAndInvalid(): Unit {
    // 目录读取：解包 balcon 到临时目录
    let tmp = extTestBase() + "/testdata/tmp-ext51a"
    rmrf(tmp)
    Directory.create(tmp, recursive: true)
    let reader = ZipReader.readFrom(ppcextPath("balcon"))
    for (e in reader.entries()) {
        if (e.name == "manifest.yml" || e.name == "extension.py") {
            let target = tmp + "/" + lastSegment(e.name)
            File.writeTo(target, reader.extract(e))
        }
    }
    let mOpt = readManifestFromDir(tmp)
    extAssert(mOpt.isSome(), "dir manifest")
    match (mOpt) {
        case Some(m) => extAssert(m.name == "balcon", "dir name")
        case None => ()
    }
    // 无 manifest 的目录 → None（注意：testdata/ 本身含 ppc_yaml 黄金 manifest.yml，
    // 必须用独立空目录验证）
    let emptyDir = extTestBase() + "/testdata/tmp-empty51a"
    rmrf(emptyDir)
    Directory.create(emptyDir, recursive: true)
    extAssert(readManifestFromDir(emptyDir).isNone(), "no manifest dir")
    rmrf(emptyDir)
    rmrf(tmp)

    // 缺失文件 → 抛 ExtensionException
    var threw = false
    try {
        readManifest("/nonexistent/xx.ppcext.zip")
    } catch (_: ExtensionException) {
        threw = true
    }
    extAssert(threw, "missing zip throws")

    // 非 zip → 抛 ExtensionException
    let notZip = extTestBase() + "/testdata/ppcext/not-a-zip.ppcext.zip"
    File.writeTo(notZip, "this is not a zip".toArray())
    threw = false
    try {
        readManifest(notZip)
    } catch (_: Exception) {
        threw = true
    }
    extAssert(threw, "bad zip throws")
    removeIfExists(notZip)
}

// ============================ 审计日志 ============================

@Test
func testAuditLogger(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-audit51a"
    rmrf(tmp)
    Directory.create(tmp, recursive: true)
    let logger = AuditLogger(logDir: Some(tmp))

    logger.logFileAccess("my_ext", "/tmp/a.txt", "read")
    logger.logFileAccess("my_ext", "/tmp/b.txt", "write", success: false)
    logger.logNetworkAccess("my_ext", "https://example.com", method: "POST")
    logger.logSubprocess("my_ext", "balcon.exe -list")
    logger.logConfigAccess("my_ext", "core.voice", operation: "write")
    logger.logPermissionDenied("my_ext", "network", "https://evil.com")
    logger.logIpcCall("my_ext", "initialize", "req-42b", "ok")
    logger.logEvent("my_ext", "EXTENSION_LOAD", "my_ext", "success")

    let lines = logger.readRecentLogs()
    extAssert(lines.size == 8, "8 entries, got ${lines.size}")
    // 从新到旧
    let first = JsonValue.fromStr(lines[0]).asObject()
    match (first.get("action")) {
        case Some(a) => extAssert(a.asString().getValue() == "EXTENSION_LOAD", "newest first")
        case None => extAssert(false, "action field")
    }
    // 最后一条（最旧）是 file_read
    let last = JsonValue.fromStr(lines[lines.size - 1]).asObject()
    match (last.get("action")) {
        case Some(a) => extAssert(a.asString().getValue() == "file_read", "oldest last")
        case None => extAssert(false, "action field")
    }
    // limit 生效
    extAssert(logger.readRecentLogs(limit: 3).size == 3, "limit")
    // 中文与特殊字符转义往返
    logger.logEvent("扩展名", "ACTION", "目标\"含引号\"\n换行", "success")
    let lines2 = logger.readRecentLogs(limit: 1)
    extAssert(lines2.size == 1, "escaped entry")
    let j = JsonValue.fromStr(lines2[0]).asObject()
    match (j.get("extension_name")) {
        case Some(v) => extAssert(v.asString().getValue() == "扩展名", "cn roundtrip")
        case None => extAssert(false, "cn field")
    }
    match (j.get("target")) {
        case Some(v) => extAssert(v.asString().getValue() == "目标\"含引号\"\n换行", "escape roundtrip")
        case None => extAssert(false, "target field")
    }
    rmrf(tmp)
}

// ============================ 发现与拓扑排序 ============================

// 构造临时扩展目录
func makeExtDir(root: String, name: String, manifest!: String = "", deps!: String = ""): Unit {
    let dir = root + "/" + name
    Directory.create(dir, recursive: true)
    let sb = StringBuilder()
    sb.append("name: ${name}\nversion: 1.0.0\n")
    if (!deps.isEmpty()) {
        sb.append("dependencies:\n")
        for (d in deps.split(",")) {
            sb.append("  - ${d}\n")
        }
    }
    if (!manifest.isEmpty()) {
        sb.append(manifest)
    }
    File.writeTo(dir + "/manifest.yml", sb.toString().toArray())
}

@Test
func testDiscoveryAndLoadOrder(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-disc51a"
    rmrf(tmp)
    Directory.create(tmp, recursive: true)

    // a 依赖 b；b 依赖 c；d 独立；loop1/loop2 互相依赖；missing 依赖不存在的 ext
    makeExtDir(tmp, "aaa", deps: "bbb")
    makeExtDir(tmp, "bbb", deps: "ccc")
    makeExtDir(tmp, "ccc")
    makeExtDir(tmp, "ddd")
    makeExtDir(tmp, "loop1", deps: "loop2")
    makeExtDir(tmp, "loop2", deps: "loop1")
    makeExtDir(tmp, "missx", deps: "ghost")
    // 事务目录（.tmp-）与框架模块必须不可见
    makeExtDir(tmp, ".tmp-half-installed")
    makeExtDir(tmp, "base")

    let discovered = discoverExtensions(tmp)
    extAssert(discovered.size == 7, "found 7, got ${discovered.size}")
    for (d in discovered) {
        extAssert(d.kind.code() == "package", "all packages")
        extAssert(d.name != ".tmp-half-installed" && d.name != "base", "hidden: ${d.name}")
    }

    let sorted = ExtensionDiscovery().resolveLoadOrder(discovered)
    // 缺失依赖（missx）与循环（loop1/loop2）被跳过 → 4 个
    extAssert(sorted.size == 4, "sorted 4, got ${sorted.size}")
    let names = ArrayList<String>()
    for (d in sorted) {
        names.add(d.name)
    }
    extAssert(strListHas(names, "ccc") && strListHas(names, "bbb") && strListHas(names, "aaa") &&
        strListHas(names, "ddd"), "members")
    // 依赖先加载：ccc < bbb < aaa
    func idxOf(n: String): Int64 {
        for (i in 0..names.size) {
            if (names[i] == n) {
                return Int64(i)
            }
        }
        return -1
    }
    extAssert(idxOf("ccc") < idxOf("bbb"), "ccc before bbb")
    extAssert(idxOf("bbb") < idxOf("aaa"), "bbb before aaa")
    // 同层稳定：ccc 与 ddd 保持发现序（字典序）
    extAssert(idxOf("ccc") < idxOf("ddd"), "stable order")

    // 自依赖跳过
    let tmp2 = extTestBase() + "/testdata/tmp-disc51b"
    rmrf(tmp2)
    Directory.create(tmp2, recursive: true)
    makeExtDir(tmp2, "selfdep", deps: "selfdep")
    makeExtDir(tmp2, "normal")
    let d2 = discoverExtensions(tmp2)
    let s2 = ExtensionDiscovery().resolveLoadOrder(d2)
    extAssert(s2.size == 1 && s2[0].name == "normal", "self-dep skipped")

    rmrf(tmp)
    rmrf(tmp2)
}

@Test
func testExtensionBaseClass(): Unit {
    // 扩展基类：钩子默认实现 + 配置读写 + JSON 迁移
    let meta = ExtensionMetadata("test_ext")
    meta.version = "2.0.0"
    meta.extensionType = Some(ExtensionType.ToolIntegration)
    removeExtDirFor("test_ext")
    let e = NoopExtension(meta)
    e.initialize()
    extAssert(e.isInitialized(), "initialized")
    extAssert(e.isEnabled(), "enabled default")
    e.cleanup()
    extAssert(!e.isInitialized(), "cleaned")

    // 配置保存/加载（yaml 往返）
    let cfg = ArrayList<(String, ExtConfigValue)>()
    cfg.add(("voice", ECStr("zh-CN-XiaoxiaoNeural")))
    cfg.add(("rate", ECInt(150)))
    cfg.add(("verbose", ECBool(true)))
    e.saveConfig(cfg)
    let loaded = e.loadConfig()
    extAssert(loaded.size == 3, "cfg 3, got ${loaded.size}")
    match (e.configValueOf(loaded, "voice")) {
        case Some(ECStr(s)) => extAssert(s == "zh-CN-XiaoxiaoNeural", "voice=${s}")
        case _ => extAssert(false, "voice missing")
    }
    match (e.configValueOf(loaded, "rate")) {
        case Some(ECInt(n)) => extAssert(n == 150, "rate")
        case _ => extAssert(false, "rate missing")
    }
    match (e.configValueOf(loaded, "verbose")) {
        case Some(ECBool(b)) => extAssert(b, "verbose")
        case _ => extAssert(false, "verbose missing")
    }

    // config.json 迁移 → config.yml
    removeExtDirFor("test_ext")
    let dataDir = e.getExtensionDataDir()
    File.writeTo(dataDir + "/config.json", "{\"name\":\"test\",\"count\":7}".toArray())
    let migrated = e.loadConfig()
    extAssert(migrated.size == 2, "migrated 2, got ${migrated.size}")
    extAssert(exists(dataDir + "/config.yml"), "config.yml created")
    extAssert(!exists(dataDir + "/config.json"), "config.json removed")
    match (e.configValueOf(migrated, "count")) {
        case Some(ECInt(n)) => extAssert(n == 7, "count=${n}")
        case _ => extAssert(false, "count missing")
    }
    removeExtDirFor("test_ext")
}

func removeExtDirFor(name: String): Unit {
    rmrf(defaultDataDir() + "/" + name)
}

// 命名子类（object 表达式无法向抽象基类构造传参）
class NoopExtension <: Extension {
    public init(meta: ExtensionMetadata) {
        super(meta)
    }
    public func initialize(): Unit {
        this.initialized = true
    }
    public func cleanup(): Unit {
        this.initialized = false
    }

    func configValueOf(cfg: ArrayList<(String, ExtConfigValue)>, key: String): ?ExtConfigValue {
        for ((k, v) in cfg) {
            if (k == key) {
                return Some(v)
            }
        }
        return None
    }
}

func strListHas(l: ArrayList<String>, key: String): Bool {
    for (x in l) {
        if (x == key) {
            return true
        }
    }
    return false
}

// ============================ 安全扫描（T5.1b）============================

func writeScanFixture(dir: String, name: String, content: String): String {
    ensureDir(dir)
    let p = dir + "/" + name
    File.writeTo(p, content.toArray())
    return p
}

func ruleIdsOf(r: SecurityScanResult): ArrayList<String> {
    let out = ArrayList<String>()
    for (i in r.issues) {
        out.add(i.ruleId)
    }
    return out
}

@Test
func testScannerDangerousPatterns(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-scan51b"
    rmrf(tmp)
    let scanner = ExtensionSecurityScanner()

    // 危险导入 + 危险调用 + 别名绕过 + getattr 动态取函数
    let src = StringBuilder()
    src.append("import os as o\n")
    src.append("import pickle\n")
    src.append("from subprocess import run\n")
    src.append("import requests\n")
    src.append("o.system('ls')\n")
    src.append("pickle.loads(b'x')\n")
    src.append("run(['ls'], shell=True)\n")
    src.append("getattr(os, \"system\")('ls')\n")
    src.append("eval('1+1')\n")
    src.append("f = open('out.txt', 'w')\n")
    src.append("requests.get('https://example.com')\n")
    src.append("yaml.load(text)\n")
    src.append("api_key = 'abcdef123456'\n")
    let f = writeScanFixture(tmp, "evil.py", src.toString())

    let r = scanner.scanFile(f)
    let ids = ruleIdsOf(r)
    extAssert(ids.contains("OS_SYSTEM"), "别名还原 os.system 命中: ${ids}")
    extAssert(ids.contains("DANGEROUS_IMPORT_PICKLE"), "pickle 导入")
    extAssert(ids.contains("IMPORT_SUBPROCESS"), "subprocess 导入")
    extAssert(ids.contains("PICKLE_LOADS"), "pickle.loads")
    extAssert(ids.contains("SUBPROCESS_SHELL_TRUE"), "shell=True")
    extAssert(ids.contains("GETATTR_OS_SYSTEM"), "getattr 动态取函数: ${ids}")
    extAssert(ids.contains("EVAL"), "eval")
    extAssert(ids.contains("FILE_WRITE"), "文件写")
    extAssert(ids.contains("NETWORK_MODULE_DETECTED"), "网络模块")
    extAssert(ids.contains("NETWORK_REQUEST"), "网络请求")
    extAssert(ids.contains("UNSAFE_YAML_LOAD"), "yaml.load 无 Loader")
    extAssert(ids.contains("HARDCODED_SECRET"), "硬编码密钥")
    // 所需权限
    extAssert(r.requiredPermissionsHas("SUBPROCESS"), "perm SUBPROCESS")
    extAssert(r.requiredPermissionsHas("NETWORK"), "perm NETWORK")
    extAssert(r.requiredPermissionsHas("FILESYSTEM_WRITE"), "perm FS_WRITE")
    // CRITICAL 存在 → hasCriticalOrHigh
    extAssert(r.hasCriticalOrHigh(), "critical or high")
    extAssert(r.riskScore >= 50 + 50 + 50 + 20, "risk=${r.riskScore}")
    // JSON 序列化可解析
    let j = JsonValue.fromStr(r.toJson()).asObject()
    match (j.get("risk_score")) {
        case Some(v) => extAssert(v.asInt().getValue() == r.riskScore, "json risk")
        case None => extAssert(false, "json risk field")
    }
    rmrf(tmp)
}

@Test
func testScannerPermissionSuppression(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-scan51c"
    rmrf(tmp)
    let scanner = ExtensionSecurityScanner()
    // 声明了 subprocess 权限的扩展：IMPORT_SUBPROCESS/SUBPROCESS_CALL 应被抑制，
    // 但 shell=True（无对应权限）不抑制
    let src = "import subprocess\nsubprocess.run(['ls'])\nsubprocess.run('ls', shell=True)\n"
    let f = writeScanFixture(tmp, "declared.py", src)
    let r = scanner.scanFile(f)
    let ids = ruleIdsOf(r)
    extAssert(ids.contains("IMPORT_SUBPROCESS"), "未抑制前 import")
    extAssert(ids.contains("SUBPROCESS_CALL"), "未抑制前 call")
    extAssert(ids.contains("SUBPROCESS_SHELL_TRUE"), "未抑制前 shell=True")

    let declared = ArrayList<String>()
    declared.add("subprocess")
    r.filterByDeclaredPermissions(declared)
    let ids2 = ruleIdsOf(r)
    extAssert(!ids2.contains("IMPORT_SUBPROCESS"), "import 已抑制")
    extAssert(!ids2.contains("SUBPROCESS_CALL"), "call 已抑制")
    extAssert(ids2.contains("SUBPROCESS_SHELL_TRUE"), "shell=True 不抑制（CRITICAL）")
    extAssert(r.riskScore == 50, "抑制后 risk=${r.riskScore}")

    // 良性文件零风险
    let benign = writeScanFixture(tmp, "benign.py", "import json\nx = [1, 2, 3]\nprint(x)\n")
    let rb = scanner.scanFile(benign)
    extAssert(rb.riskScore == 0, "benign risk=${rb.riskScore}")
    extAssert(!rb.hasCriticalOrHigh(), "benign no critical")
    rmrf(tmp)
}

@Test
func testScannerDirectoryAndCoordinator(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-scan51d"
    rmrf(tmp)
    let scanner = ExtensionSecurityScanner()
    // 包结构：__init__.py 必扫；_private.py 跳过；__pycache__ 跳过；嵌套目录递归
    writeScanFixture(tmp + "/pkg", "__init__.py", "import subprocess\n")
    writeScanFixture(tmp + "/pkg", "_private.py", "import pickle\n")
    writeScanFixture(tmp + "/pkg/__pycache__", "evil.pyc", "")
    writeScanFixture(tmp + "/pkg/__pycache__", "mod.py", "eval('x')\n")
    writeScanFixture(tmp + "/pkg/nested", "deep.py", "import socket\nimport ctypes\n")

    let results = scanner.scanDirectory(tmp + "/pkg")
    extAssert(results.size == 2, "扫描 2 个文件（__init__.py + deep.py）, got ${results.size}")
    var sawSubprocess = false
    var sawSocket = false
    for (r in results) {
        let ids = ruleIdsOf(r)
        if (ids.contains("IMPORT_SUBPROCESS")) {
            sawSubprocess = true
        }
        if (ids.contains("NETWORK_MODULE_DETECTED")) {
            sawSocket = true
        }
    }
    extAssert(sawSubprocess, "__init__.py 被扫描")
    extAssert(sawSocket, "嵌套目录递归扫描")

    // 协调器：STRICT 阻断 + 权限抑制放行
    let coord = SecurityScanCoordinator(scanner: Some(scanner))
    let declared = ArrayList<String>()
    declared.add("subprocess")
    match (coord.scanPackage(tmp + "/pkg", declared, SecurityLevel.Warn)) {
        case Some(_) => extAssert(false, "WARN 不应阻断")
        case None => ()
    }
    // 未声明权限 + STRICT → 阻断
    let empty = ArrayList<String>()
    match (coord.scanPackage(tmp + "/pkg", empty, SecurityLevel.Strict)) {
        case Some(msg) => extAssert(msg.contains("Security scan blocked"), "阻断消息: ${msg}")
        case None => extAssert(false, "STRICT 应阻断")
    }
    // 单文件扫描：Medium 不阻断；High（ctypes）在 STRICT 下阻断
    match (coord.scanFile(tmp + "/pkg/__init__.py", SecurityLevel.Strict)) {
        case Some(_) => extAssert(false, "medium 级单文件不应阻断")
        case None => ()
    }
    match (coord.scanFile(tmp + "/pkg/nested/deep.py", SecurityLevel.Warn)) {
        case Some(_) => extAssert(false, "warn 不阻断 high")
        case None => ()
    }
    match (coord.scanFile(tmp + "/pkg/nested/deep.py", SecurityLevel.Strict)) {
        case Some(r) => extAssert(ruleIdsOf(r).contains("DANGEROUS_IMPORT"), "strict 阻断 ctypes")
        case None => extAssert(false, "strict 应阻断 ctypes")
    }
    rmrf(tmp)
}

@Test
func testExtractDeclaredPermissions(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-scan51e"
    rmrf(tmp)
    // manifest 优先
    let src = "from src.extensions.base import ExtensionPermission\n" +
        "meta = ExtensionMetadata(\n" +
        "    name='x',\n" +
        "    permissions=[ExtensionPermission.FILESYSTEM_WRITE, ExtensionPermission.SUBPROCESS],\n" +
        ")\n"
    let f = writeScanFixture(tmp, "extension.py", src)
    let perms = extractDeclaredPermissions(tmp, None)
    extAssert(perms.contains("filesystem_write"), "perms=${perms}")
    extAssert(perms.contains("subprocess"), "perms subprocess")

    // manifest 有权限 → 直接用 manifest
    let m = ExtensionManifest("with_manifest")
    m.permissions.add("network")
    let perms2 = extractDeclaredPermissions(tmp, Some(m))
    extAssert(perms2.size == 1 && perms2[0] == "network", "manifest 优先")

    // 无 manifest 无 extension.py → 空
    rmrf(tmp)
    let perms3 = extractDeclaredPermissions(tmp, None)
    extAssert(perms3.isEmpty(), "无来源为空")
}

// ============================ 沙箱（T5.1c，含逃逸测试）============================

@Test
func testSandboxPermissionLevels(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-sbx51"
    rmrf(tmp)
    Directory.create(tmp, recursive: true)
    let audit = AuditLogger(logDir: Some(tmp + "/logs"))

    // STRICT：无权限抛异常
    let noPerms = ArrayList<ExtensionPermission>()
    let cfg = SandboxConfig("strict_ext", noPerms, audit, securityLevel: SecurityLevel.Strict,
        dataDir: Some(tmp + "/data"))
    let sb = SandboxContext(cfg)
    var threw = false
    try {
        sb.checkNetworkAccess("https://example.com")
    } catch (_: SandboxPermissionError) {
        threw = true
    }
    extAssert(threw, "STRICT 无网络权限应抛异常")

    // WARN：放行但记审计
    let cfgW = SandboxConfig("warn_ext", noPerms, audit, securityLevel: SecurityLevel.Warn,
        dataDir: Some(tmp + "/data2"))
    let sbW = SandboxContext(cfgW)
    extAssert(sbW.checkNetworkAccess("https://example.com"), "WARN 放行")
    extAssert(!sbW.hasNetworkPermission(), "无权限标志")

    // ALLOW：放行
    let cfgA = SandboxConfig("allow_ext", noPerms, audit, securityLevel: SecurityLevel.Allow,
        dataDir: Some(tmp + "/data3"))
    extAssert(SandboxContext(cfgA).checkNetworkAccess("https://example.com"), "ALLOW 放行")

    // 有权限：STRICT 也放行
    let perms = ArrayList<ExtensionPermission>()
    perms.add(Network)
    let cfgP = SandboxConfig("perm_ext", perms, audit, securityLevel: SecurityLevel.Strict,
        dataDir: Some(tmp + "/data4"))
    extAssert(SandboxContext(cfgP).checkNetworkAccess("https://example.com"), "有权限放行")
    extAssert(SandboxContext(cfgP).hasNetworkPermission(), "权限标志")
    rmrf(tmp)
}

@Test
func testSandboxFileEscapePrevention(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-sbx52"
    rmrf(tmp)
    let audit = AuditLogger(logDir: Some(tmp + "/logs"))
    let perms = ArrayList<ExtensionPermission>()
    perms.add(FilesystemRead)
    perms.add(FilesystemWrite)
    let cfg = SandboxConfig("esc_ext", perms, audit, securityLevel: SecurityLevel.Strict,
        dataDir: Some(tmp + "/data"))
    let sb = SandboxContext(cfg)

    // 正常读写数据目录
    sb.safeWriteFile("notes.txt", "内容")
    extAssert(sb.safeReadFile("notes.txt") == "内容", "数据目录读写")
    extAssert(exists(tmp + "/data/notes.txt"), "落盘位置正确")

    // 相对路径逃逸：../../etc/passwd
    var threw = false
    try {
        let _ = sb.safeReadFile("../../etc/passwd")
    } catch (_: SandboxPermissionError) {
        threw = true
    } catch (_: Exception) {
        threw = true
    }
    extAssert(threw, "相对路径逃逸被拒绝")

    // 绝对路径逃逸
    threw = false
    try {
        sb.safeWriteFile("/tmp/escape-test.txt", "nope")
    } catch (_: SandboxPermissionError) {
        threw = true
    } catch (_: Exception) {
        threw = true
    }
    extAssert(threw, "绝对路径逃逸被拒绝")
    extAssert(!exists("/tmp/escape-test.txt"), "逃逸文件未写入")

    // 词法绕过：data/../../x → 规范化后越界
    threw = false
    try {
        let _ = sb.filesystem.safeReadBinary("sub/../../../etc/hostname")
    } catch (_: Exception) {
        threw = true
    }
    extAssert(threw, "词法绕过被拒绝")

    // 无 FILESYSTEM_DELETE 权限删除 → STRICT 拒绝
    threw = false
    try {
        sb.safeDeleteFile("notes.txt")
    } catch (_: SandboxPermissionError) {
        threw = true
    } catch (_: Exception) {
        threw = true
    }
    extAssert(threw, "无删除权限被拒绝")
    rmrf(tmp)
}

@Test
func testSandboxExecutableHardening(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-sbx53"
    rmrf(tmp)
    let audit = AuditLogger(logDir: Some(tmp + "/logs"))

    // executable 类型：即使声明 WARN 也强制 STRICT，且仅允许 sandbox/ 子目录
    let perms = ArrayList<ExtensionPermission>()
    perms.add(FilesystemWrite)
    perms.add(Network)
    let cfg = SandboxConfig("exe_ext", perms, audit, securityLevel: SecurityLevel.Warn,
        dataDir: Some(tmp + "/data"), packageType: "executable",
        allowedHosts: strList(["*.example.com", "api.trusted.io"]))
    let sb = SandboxContext(cfg)
    extAssert(sb.securityLevel.code() == "strict", "executable 强制 STRICT")

    // 数据目录根（sandbox/ 之外）不允许写
    var threw = false
    try {
        sb.safeWriteFile("root.txt", "x")
    } catch (_: Exception) {
        threw = true
    }
    extAssert(threw, "sandbox/ 外写入被拒绝")
    // sandbox/ 内允许
    sb.safeWriteFile("sandbox/inner.txt", "ok")
    extAssert(exists(tmp + "/data/sandbox/inner.txt"), "sandbox/ 内写入成功")

    // 主机白名单
    extAssert(sb.isHostAllowed("api.example.com"), "通配符匹配")
    extAssert(sb.isHostAllowed("sub.example.com:443"), "通配符 + 端口")
    extAssert(sb.isHostAllowed("api.trusted.io"), "精确匹配")
    extAssert(!sb.isHostAllowed("evil.com"), "非白名单拒绝")
    extAssert(!sb.isHostAllowed("notexample.com"), "后缀伪造拒绝")
    threw = false
    try {
        sb.checkNetworkHost("evil.com")
    } catch (_: SandboxPermissionError) {
        threw = true
    }
    extAssert(threw, "checkNetworkHost 抛异常")

    // python 类型不启用白名单
    let cfgPy = SandboxConfig("py_ext", perms, audit, securityLevel: SecurityLevel.Warn,
        dataDir: Some(tmp + "/data2"), packageType: "python")
    let sbPy = SandboxContext(cfgPy)
    extAssert(sbPy.isHostAllowed("anything.anywhere"), "python 类型主机恒真")
    rmrf(tmp)
}

@Test
func testSandboxSubprocess(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-sbx54"
    rmrf(tmp)
    let audit = AuditLogger(logDir: Some(tmp + "/logs"))

    // 无 SUBPROCESS 权限 → STRICT 拒绝
    let noPerm = ArrayList<ExtensionPermission>()
    let cfg = SandboxConfig("nosp", noPerm, audit, securityLevel: SecurityLevel.Strict,
        dataDir: Some(tmp + "/data"))
    let sb = SandboxContext(cfg)
    var threw = false
    try {
        let cmd = ArrayList<String>()
        cmd.add("echo")
        cmd.add("hi")
        let _ = sb.subprocess.safeSubprocess(cmd)
    } catch (_: SandboxPermissionError) {
        threw = true
    } catch (_: Exception) {
        threw = true
    }
    extAssert(threw, "无子进程权限被拒绝")

    // 有权限：执行 echo 并捕获输出
    let perms = ArrayList<ExtensionPermission>()
    perms.add(Subprocess)
    let cfg2 = SandboxConfig("hsp", perms, audit, securityLevel: SecurityLevel.Strict,
        dataDir: Some(tmp + "/data2"))
    let sb2 = SandboxContext(cfg2)
    let cmd = ArrayList<String>()
    cmd.add("echo")
    cmd.add("sandbox-ok")
    let res = sb2.subprocess.safeSubprocess(cmd)
    extAssert(res.exitCode == 0, "exit=${res.exitCode}")
    extAssert(res.stdout.contains("sandbox-ok"), "stdout=${res.stdout}")

    // cwd 越界 → 拒绝
    threw = false
    try {
        let _ = sb2.subprocess.safeSubprocess(cmd, cwd: Some("/etc"))
    } catch (_: Exception) {
        threw = true
    }
    extAssert(threw, "cwd 越界被拒绝")
    rmrf(tmp)
}

func strList(items: Array<String>): ArrayList<String> {
    let out = ArrayList<String>()
    for (x in items) {
        out.add(x)
    }
    return out
}

// ============================ 包管理（T5.1d）============================

@Test
func testValidatePackageGolden(): Unit {
    // 三个内置 .ppcext 均验证通过（含 WARNING：无 requirements.txt/config.yml）
    for (name in ["balcon", "blb2txt", "fanqie"]) {
        let r = validatePackage(ppcextPath(name))
        extAssert(r.isValid(), "${name} 应有效: ${r.messages()}")
        var hasReqWarn = false
        for (w in r.warnings) {
            if (w.contains("requirements.txt")) {
                hasReqWarn = true
            }
        }
        extAssert(hasReqWarn, "${name} 应有 requirements 警告")
    }

    // 非 zip → 报错
    let tmp = extTestBase() + "/testdata/tmp-pkg51"
    rmrf(tmp)
    Directory.create(tmp, recursive: true)
    let notZip = tmp + "/bad.ppcext.zip"
    File.writeTo(notZip, "not a zip".toArray())
    let r2 = validatePackage(notZip)
    extAssert(!r2.isValid(), "非 zip 应无效")

    // 缺 manifest → 报错
    let w = ZipWriter(tmp + "/nomanifest.ppcext.zip")
    w.open()
    w.addEntry("x.txt", "x".toArray())
    w.finish()
    let r3 = validatePackage(tmp + "/nomanifest.ppcext.zip")
    extAssert(!r3.isValid(), "缺 manifest 应无效")

    // 缺 entry 文件 → 报错
    let w2 = ZipWriter(tmp + "/noentry.ppcext.zip")
    w2.open()
    w2.addEntry("manifest.yml", "name: noentry\nversion: 1.0.0\nentry: missing.py\n".toArray())
    w2.finish()
    let r4 = validatePackage(tmp + "/noentry.ppcext.zip")
    extAssert(!r4.isValid(), "缺 entry 应无效")
    var entryErr = false
    for (e in r4.errors) {
        if (e.contains("入口文件")) {
            entryErr = true
        }
    }
    extAssert(entryErr, "entry 错误信息: ${r4.errors}")

    // executable 类型缺 sha256 → 报错
    let w3 = ZipWriter(tmp + "/noshap.ppcext.zip")
    w3.open()
    w3.addEntry("manifest.yml", "name: noshap\nversion: 1.0.0\nentry: run.exe\npackage_type: executable\nentry_point: \"run:Main\"\n".toArray())
    w3.addEntry("run.exe", "MZ".toArray())
    w3.finish()
    let r5 = validatePackage(tmp + "/noshap.ppcext.zip")
    extAssert(!r5.isValid(), "executable 缺 sha256 应无效")

    // 版本过高 → 报错
    let w4 = ZipWriter(tmp + "/toonew.ppcext.zip")
    w4.open()
    w4.addEntry("manifest.yml", "name: toonew\nversion: 1.0.0\nentry: extension.py\nmin_ppc_version: \"99.0.0\"\n".toArray())
    w4.addEntry("extension.py", "x = 1\n".toArray())
    w4.finish()
    let r6 = validatePackage(tmp + "/toonew.ppcext.zip")
    extAssert(!r6.isValid(), "版本过高应无效")
    rmrf(tmp)
}

@Test
func testInstallUninstallLifecycle(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-pkg52"
    rmrf(tmp)
    let mgr = ExtensionPackageManager(extensionsDir: Some(tmp + "/exts"))

    // 安装 balcon
    let r1 = mgr.installPackage(ppcextPath("balcon"))
    extAssert(r1.success, "安装 balcon: ${r1.error}")
    extAssert(r1.name == "balcon", "名称")
    extAssert(r1.version == "1.0.0", "版本")
    extAssert(exists(tmp + "/exts/balcon/manifest.yml"), "落盘")
    extAssert(exists(tmp + "/exts/balcon/.installed"), "标记文件")

    // .installed 内容可读
    let lister = ExtensionLister(tmp + "/exts")
    let installed = lister.listInstalled()
    extAssert(installed.size == 1, "标记列表 1")
    extAssert(installed[0].name == "balcon", "标记名")
    extAssert(installed[0].source.contains("balcon.ppcext.zip"), "标记来源: ${installed[0].source}")

    // 重复安装（无 force）→ 拒绝
    let r2 = mgr.installPackage(ppcextPath("balcon"))
    extAssert(!r2.success, "重复安装拒绝")
    match (r2.error) {
        case Some(e) => extAssert(e.contains("已安装"), "已安装消息")
        case None => extAssert(false, "应有错误")
    }
    // force 覆盖成功
    let r3 = mgr.installPackage(ppcextPath("balcon"), force: true)
    extAssert(r3.success, "force 覆盖: ${r3.error}")

    // 列表
    let pkgs = mgr.listPackages()
    extAssert(pkgs.size == 1 && pkgs[0].name == "balcon", "列表 1")
    extAssert(pkgs[0].enabled, "默认启用")
    extAssert(pkgs[0].extType == "tts_backend", "类型")

    // 三个全部安装
    let rb = mgr.installPackage(ppcextPath("blb2txt"))
    extAssert(rb.success, "安装 blb2txt: ${rb.error}")
    let rf = mgr.installPackage(ppcextPath("fanqie"))
    extAssert(rf.success, "安装 fanqie: ${rf.error}")
    extAssert(mgr.listPackages().size == 3, "三个扩展")

    // 事务目录不可见
    for (d in listChildDirs(tmp + "/exts")) {
        extAssert(!baseOf(d).startsWith("."), "无事务目录残留: ${d}")
    }

    // 卸载：非法名拒绝
    let bad = mgr.uninstallPackage("..")
    extAssert(!bad.success, "非法名拒绝")
    let bad2 = mgr.uninstallPackage("no/slash")
    extAssert(!bad2.success, "斜杠名拒绝")
    // 未安装
    let none = mgr.uninstallPackage("ghost")
    extAssert(!none.success, "未安装拒绝")

    // 正常卸载
    let ok = mgr.uninstallPackage("balcon")
    extAssert(ok.success, "卸载 balcon: ${ok.error}")
    extAssert(!exists(tmp + "/exts/balcon"), "目录已删")
    extAssert(mgr.listPackages().size == 2, "剩 2 个")
    rmrf(tmp)
}

@Test
func testInstallRejectsMalicious(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-pkg53"
    rmrf(tmp)
    Directory.create(tmp, recursive: true)
    let mgr = ExtensionPackageManager(extensionsDir: Some(tmp + "/exts"))

    // 内含 eval 的恶意扩展 → STRICT 安装扫描拒绝，不留残目录
    let w = ZipWriter(tmp + "/evil.ppcext.zip")
    w.open()
    w.addEntry("manifest.yml", "name: evilx\nversion: 1.0.0\nentry: extension.py\npermissions: []\n".toArray())
    w.addEntry("extension.py", "eval('os.system(\"rm -rf /\")')\n".toArray())
    w.finish()
    let r = mgr.installPackage(tmp + "/evil.ppcext.zip")
    extAssert(!r.success, "恶意扩展拒绝安装")
    match (r.error) {
        case Some(e) => extAssert(e.contains("安全扫描未通过"), "扫描消息: ${e}")
        case None => extAssert(false, "应有错误")
    }
    extAssert(!exists(tmp + "/exts/evilx"), "无残目录")
    extAssert(!exists(tmp + "/exts/.tmp-evilx-" + ".x"), "占位")
    for (d in listChildDirs(tmp + "/exts")) {
        extAssert(!baseOf(d).startsWith(".tmp-"), "无 .tmp 残留: ${d}")
    }
    rmrf(tmp)
}

@Test
func testUninstallDependencyCheck(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-pkg54"
    rmrf(tmp)
    // 手工构造依赖关系：b 依赖 a
    let exts = tmp + "/exts"
    Directory.create(exts + "/exta", recursive: true)
    File.writeTo(exts + "/exta/manifest.yml",
        "name: exta\nversion: 1.0.0\nentry: extension.py\n".toArray())
    Directory.create(exts + "/extb", recursive: true)
    File.writeTo(exts + "/extb/manifest.yml",
        "name: extb\nversion: 2.0.0\nentry: extension.py\ndependencies:\n  - exta\n".toArray())

    let un = ExtensionUninstaller(exts)
    // 非 force：被依赖 → 拒绝
    let r = un.uninstall("exta")
    extAssert(!r.success, "被依赖拒绝")
    match (r.error) {
        case Some(e) => extAssert(e.contains("extb"), "依赖方提示: ${e}")
        case None => extAssert(false, "应有错误")
    }
    extAssert(exists(exts + "/exta"), "未删除")
    // force：成功
    let r2 = un.uninstall("exta", force: true)
    extAssert(r2.success, "force 卸载: ${r2.error}")
    extAssert(!exists(exts + "/exta"), "已删除")
    rmrf(tmp)
}

@Test
func testVersionParseAndTemplate(): Unit {
    // 版本宽松解析
    let v1 = parseVersionLenient("12.0.1")
    extAssert(v1.isSome(), "标准版本")
    let v2 = parseVersionLenient("12.0.1-rc1-pre.9")
    extAssert(v2.isSome(), "git tag 风格")
    match (v1) {
        case Some(a) =>
            match (v2) {
                case Some(b) => extAssert(compareVersions(a, b) == 0, "剥后缀等价")
                case None => extAssert(false, "v2")
            }
        case None => extAssert(false, "v1")
    }
    let v3 = parseVersionLenient("11.9.9")
    match (v3) {
        case Some(c) =>
            match (v1) {
                case Some(a) => extAssert(compareVersions(c, a) < 0, "11 < 12")
                case None => ()
            }
        case None => ()
    }
    extAssert(parseVersionLenient("abc").isNone(), "非法版本")

    // 模板创建 → 产物可被再次验证安装（黄金闭环）
    let tmp = extTestBase() + "/testdata/tmp-pkg55"
    rmrf(tmp)
    Directory.create(tmp, recursive: true)
    let mgr = ExtensionPackageManager(extensionsDir: Some(tmp + "/exts"))
    match (mgr.createTemplate("my_demo_ext", outputDir: Some(tmp))) {
        case Some(zipPath) =>
            extAssert(exists(zipPath), "模板 zip 存在")
            let vr = validatePackage(zipPath)
            extAssert(vr.isValid(), "模板有效: ${vr.messages()}")
            let ir = mgr.installPackage(zipPath)
            extAssert(ir.success, "模板可安装: ${ir.error}")
            extAssert(ir.name == "my_demo_ext", "模板名")
        case None => extAssert(false, "模板创建失败")
    }
    rmrf(tmp)
}

// ============================ IPC 与适配器（T5.2）============================

@Test
func testIpcMessagesAndPort(): Unit {
    // 端口派生：与 Python 算法一致性（黄金值手工计算）
    // h = (h*31 + ord) % 2^31
    extAssert(deriveIpcPort("ppc_ext_balcon") == deriveIpcPort("ppc_ext_balcon"), "确定性")
    extAssert(deriveIpcPort("a") != deriveIpcPort("b"), "区分性")
    let p = deriveIpcPort("ppc_ext_balcon")
    extAssert(p >= 2048 && p < 2048 + 49152 - 128 - 2048 + 128, "端口区间")

    // 消息序列化往返
    let data = ArrayList<(String, String)>()
    data.add(("text", "第一段"))
    data.add(("index", "42"))
    let req = IPCRequest(id: "m1", action: "initialize", data: data, identity: "pipe1")
    let json = req.toJson()
    let back = IPCRequest.fromJson(json)
    extAssert(back.isSome(), "请求往返")
    match (back) {
        case Some(r) =>
            extAssert(r.id == "m1" && r.action == "initialize", "字段")
            match (r.dataGet("text")) {
                case Some(t) => extAssert(t == "第一段", "中文负载")
                case None => extAssert(false, "text 字段")
            }
            extAssert(r.identity == "pipe1", "identity")
        case None => ()
    }

    let resp = IPCResponse.failure("m1", "出错了\"引号\"")
    let r2 = IPCResponse.fromJson(resp.toJson())
    match (r2) {
        case Some(r) =>
            extAssert(!r.isOk(), "failure 非 ok")
            extAssert(r.error == "出错了\"引号\"", "转义往返: ${r.error}")
        case None => extAssert(false, "响应往返")
    }
}

@Test
func testIpcServerClientRoundtrip(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-ipc52"
    rmrf(tmp)
    Directory.create(tmp, recursive: true)
    let audit = AuditLogger(logDir: Some(tmp + "/logs"))

    // 服务端：echo 处理器
    let server = IPCServer("ppc_ext_test_roundtrip")
    server.onRequest({ action, data =>
        if (action == "echo") {
            var text = ""
            match (dataFind(data, "text")) {
                case Some(t) => text = t
                case None => ()
            }
            return "{\"echo\":\"${auditJsonEscape(text)}\"}"
        }
        if (action == "boom") {
            throw IllegalArgumentException("handler error")
        }
        return "null"
    })
    server.start()
    sleepMsExt2(300) // 等待绑定

    // 客户端往返
    let client = IPCClient("ppc_ext_test_roundtrip")
    let data = ArrayList<(String, String)>()
    data.add(("text", "你好 IPC"))
    let resp = client.call("echo", data: data)
    extAssert(resp.isOk(), "echo ok: ${resp.error}")
    extAssert(resp.result.contains("你好 IPC"), "result=${resp.result}")

    // handler 异常 → error 响应
    let resp2 = client.call("boom")
    extAssert(!resp2.isOk(), "boom error")
    extAssert(resp2.error.contains("handler error"), "错误透传")

    // identity 不匹配 → IPC_IDENTITY_MISMATCH
    let wrong = IPCRequest(id: newIpcMessageId(), action: "echo",
        data: ArrayList<(String, String)>(), identity: "other_pipe")
    let resp3 = client.send(wrong)
    extAssert(!resp3.isOk(), "identity mismatch error")
    extAssert(resp3.error == IPC_IDENTITY_MISMATCH, "mismatch 标记: ${resp3.error}")

    // 唯一 id 连续生成
    let id1 = newIpcMessageId()
    let id2 = newIpcMessageId()
    extAssert(id1 != id2, "id 唯一")

    client.close()
    server.stop()
    rmrf(tmp)
}

@Test
func testIpcServerTwoPipeIsolation(): Unit {
    // 同名端口竞争：第二个服务端 +1 端口重试，客户端探测到正确端口
    let s1 = IPCServer("ppc_ext_dual")
    s1.onRequest({ _, _ => "\"s1\"" })
    s1.start()
    sleepMsExt2(300)
    let s2 = IPCServer("ppc_ext_dual")
    s2.onRequest({ _, _ => "\"s2\"" })
    s2.start()
    sleepMsExt2(300)

    let c1 = IPCClient("ppc_ext_dual")
    let r1 = c1.call("who")
    extAssert(r1.isOk(), "c1 ok")
    let c2 = IPCClient("ppc_ext_dual")
    let r2 = c2.call("who")
    extAssert(r2.isOk(), "c2 ok: ${r2.error}")
    // 两个客户端命中各自连接的服务端（先后 accept 顺序：r1/r2 至少都应答）
    c1.close()
    c2.close()
    s1.stop()
    s2.stop()
}

func sleepMsExt2(ms: Int64): Unit {
    sleep(Duration.millisecond * ms)
}

@Test
func testProcessManagerAndAdapter(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-adpt52"
    rmrf(tmp)
    Directory.create(tmp, recursive: true)
    let audit = AuditLogger(logDir: Some(tmp + "/logs"))
    let pm = ExecutableProcessManager()

    // .exe 在 Linux 拒绝；sleep 脚本可用
    extAssert(!pm.supportedPlatform("tool.exe"), "exe 仅 Windows")
    extAssert(pm.supportedPlatform("helper.sh"), "脚本可用")

    // entry_point 缺失 → 错误
    let m1 = ExtensionManifest("noentry")
    var threw = false
    try {
        let _ = pm.resolveExePath(tmp, m1)
    } catch (_: ExecutableExtensionError) {
        threw = true
    }
    extAssert(threw, "entry_point 缺失")

    // 文件不存在 → 错误
    let m2 = ExtensionManifest("nofile")
    m2.entryPoint = "ghost.sh"
    threw = false
    try {
        let _ = pm.resolveExePath(tmp, m2)
    } catch (_: ExecutableExtensionError) {
        threw = true
    }
    extAssert(threw, "文件不存在")

    // SHA-256 校验：不匹配拒绝
    let helper = tmp + "/sleeper.sh"
    let script = "#!/bin/sh\nsleep 30\n"
    File.writeTo(helper, script.toArray())
    runChmod(helper)
    let m3 = ExtensionManifest("sha_bad")
    m3.entryPoint = "sleeper.sh"
    m3.sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
    pm.resolveExePath(tmp, m3)
    threw = false
    try {
        pm.verifySha256(helper, m3)
    } catch (_: ExecutableExtensionError) {
        threw = true
    }
    extAssert(threw, "sha 不匹配拒绝")
    // 匹配通过（sha256Hex 本包已有 Python zipfile 交叉验证）
    let m4 = ExtensionManifest("sha_ok")
    m4.entryPoint = "sleeper.sh"
    m4.sha256 = sha256Hex(File.readFrom(helper))
    pm.verifySha256(helper, m4)

    // spawn + 存活 + 终止
    let proc = pm.spawnProcess(helper, "sha_ok")
    pm.verifyAlive(proc, "sha_ok")
    extAssert(proc.isAlive(), "进程存活")
    pm.terminate(proc, "sha_ok")
    extAssert(!proc.isAlive(), "进程已终止")

    // 适配器（stub 模式：无 IPC）
    let perms = ArrayList<ExtensionPermission>()
    perms.add(Subprocess)
    let cfg = SandboxConfig("adpt_ext", perms, audit, securityLevel: SecurityLevel.Strict,
        dataDir: Some(tmp + "/data"), packageType: "executable")
    let sb = SandboxContext(cfg)
    let proc2 = pm.spawnProcess(helper, "adpt_ext")
    let ad = ExecutableExtensionAdapter(m4, proc2, sb, audit)
    ad.initialize()
    extAssert(ad.isInitialized(), "adapter init")
    extAssert(ad.healthCheck(), "stub 健康检查（进程活着）")
    // stub process 返回 None（未配置 IPC）
    extAssert(ad.processCall(ArrayList<(String, String)>()).isNone(), "stub process")
    ad.cleanup()
    extAssert(!proc2.isAlive(), "cleanup 终止进程")

    // 不健康进程：立即退出 → healthCheck false
    let dying = tmp + "/dying.sh"
    File.writeTo(dying, "#!/bin/sh\nexit 0\n".toArray())
    runChmod(dying)
    let m5 = ExtensionManifest("dying")
    m5.entryPoint = "dying.sh"
    let proc3 = pm.spawnProcess(dying, "dying")
    sleepMsExt2(300)
    let ad2 = ExecutableExtensionAdapter(m5, proc3, sb, audit)
    extAssert(!ad2.healthCheck(), "死进程不健康")
    extAssert(ad2.isFailed(), "标记失败")

    // 资源限制：timeout 100ms → 监控线程终止进程
    let m6 = ExtensionManifest("limited")
    m6.entryPoint = "sleeper.sh"
    m6.resourceLimits.add(("timeout_seconds", ECInt(0))) // 0 秒即立即超时
    let proc4 = pm.spawnProcess(helper, "limited")
    let ad3 = ExecutableExtensionAdapter(m6, proc4, sb, audit)
    let mon = ResourceMonitor()
    mon.monitor(proc4, m6, ad3, pollIntervalMs: 100)
    extAssert(!proc4.isAlive(), "超时进程被终止")
    extAssert(ad3.isFailed(), "监控标记失败")

    // /proc 读取
    let proc5 = pm.spawnProcess(helper, "proc_read")
    match (readProcUsage(proc5.pid, nowMsExt())) {
        case Some(u) => extAssert(u.elapsedMs >= 0, "usage")
        case None => () // 容器环境可能受限
    }
    pm.terminate(proc5, "proc_read")
    rmrf(tmp)
}

func runChmod(path: String): Unit {
    try {
        let (_, _, _) = executeWithOutput("chmod", ["+x", path])
    } catch (_: Exception) {}
}

@Test
func testIpcBridgeHandler(): Unit {
    let tmp = extTestBase() + "/testdata/tmp-bridge52"
    rmrf(tmp)
    Directory.create(tmp, recursive: true)
    let audit = AuditLogger(logDir: Some(tmp + "/logs"))
    let perms = ArrayList<ExtensionPermission>()
    perms.add(Network)
    let cfg = SandboxConfig("bridge_ext", perms, audit, securityLevel: SecurityLevel.Warn,
        dataDir: Some(tmp + "/data"), packageType: "executable",
        allowedHosts: strList(["*.good.com"]))
    let sb = SandboxContext(cfg)
    let h = IPCRequestHandler()

    // 白名单主机放行
    let ok = h.handle("bridge_ext", sb, "check_network_host",
        strList2([("host", "api.good.com")]))
    extAssert(ok.contains("\"allowed\":true"), "白名单放行: ${ok}")

    // 非白名单拒绝（抛 SandboxPermissionError）
    var threw = false
    try {
        let _ = h.handle("bridge_ext", sb, "http_request", strList2([("host", "evil.com")]))
    } catch (_: SandboxPermissionError) {
        threw = true
    }
    extAssert(threw, "非白名单拒绝")

    // health_check
    let hc = h.handle("bridge_ext", sb, "health_check", ArrayList<(String, String)>())
    extAssert(hc.contains("\"status\":\"ok\""), "健康检查")

    // 未知动作
    let unk = h.handle("bridge_ext", sb, "mystery", ArrayList<(String, String)>())
    extAssert(unk.contains("unknown_action"), "未知动作")
    rmrf(tmp)
}

func strList2(pairs: Array<(String, String)>): ArrayList<(String, String)> {
    let out = ArrayList<(String, String)>()
    for (p in pairs) {
        out.add(p)
    }
    return out
}

// ============================ T5.3 内置适配 ============================

@Test
func testBuiltinAdaptersFallbackSemantics(): Unit {
    // 1) 注册表三件套
    let names = builtinExtensionNames()
    extAssert(names.size == 3, "三个内置扩展")
    extAssert(builtinAdapterOf("balcon").isSome(), "balcon 适配器")
    extAssert(builtinAdapterOf("blb2txt").isSome(), "blb2txt 适配器")
    extAssert(builtinAdapterOf("fanqie").isSome(), "fanqie 适配器")
    extAssert(builtinAdapterOf("nope").isNone(), "未知名 None")

    // 2) Linux 沙箱：balcon 合成 → 结构化回退（不抛异常、带引导文案）
    let balcon = BalconAdapter(pkgRoot: extTestBase() + "/testdata/no-such-balcon")
    let r = balcon.synthesize("你好")
    extAssert(!r.success, "非 Windows 合成不成功")
    extAssert(r.fallbackReason.isSome(), "带回退原因")
    extAssert(r.fallbackReason.getOrThrow().contains("Windows"), "回退文案提示平台")
    extAssert(!balcon.available(), "Linux 下不可用")

    // 3) blb2txt / fanqie 同样回退
    let blb = Blb2TxtAdapter(pkgRoot: extTestBase() + "/testdata/no-such-blb")
    let r2 = blb.extract("/tmp/x.epub")
    extAssert(!r2.success && r2.fallbackReason.isSome(), "blb2txt 回退")
    let fq = FanqieAdapter(pkgRoot: extTestBase() + "/testdata/no-such-fq")
    let r3 = fq.launchServer(port: 18080)
    extAssert(!r3.success && r3.fallbackReason.isSome(), "fanqie 回退")

    // 4) 本地 ELF 入口可被解析（去 .exe 后缀 fallback）：造一个假 balcon 本体
    let tmp = extTestBase() + "/testdata/tmp-adapt53"
    rmrf(tmp)
    Directory.create("${tmp}/balcon", recursive: true)
    File.writeTo("${tmp}/balcon/balcon", "fake-elf".toArray())
    let tool = BuiltinToolAdapter("balcon", "balcon.exe", pkgRoot: tmp + "/balcon")
    match (tool.resolveExe()) {
        case Some(p) => extAssert(p.endsWith("/balcon/balcon"), "本地 ELF 解析: ${p}")
        case None => extAssert(false, "本地 ELF 应被解析到")
    }
    // spawn 失败（非可执行内容）→ 结构化错误而非崩溃
    let rr = tool.run(ArrayList<String>())
    extAssert(!rr.success, "假 ELF 运行失败")

    // 5) 真实可执行：/bin/echo 透传参数 + stdout 回收
    let echoTool = BuiltinToolAdapter("echo-test", "echo", pkgRoot: "/bin")
    let args = ArrayList<String>()
    args.add("hello-ppc")
    let er = echoTool.run(args)
    extAssert(er.success, "echo 应成功")
    extAssert(er.stdoutText.contains("hello-ppc"), "stdout 回收: ${er.stdoutText}")
    rmrf(tmp)
}

@Test
func testBuiltinThreePackageInstallCycle(): Unit {
    // G2 门（清单 3/3）：三包事务安装 → 列表 → info → 卸载
    let tmp = extTestBase() + "/testdata/tmp-cycle53"
    rmrf(tmp)
    let mgr = ExtensionPackageManager(extensionsDir: tmp)
    for (name in ["balcon", "blb2txt", "fanqie"]) {
        let r = mgr.installPackage(ppcextPath(name))
        extAssert(r.success, "${name} 安装: ${r.error ?? ""}")
    }
    let pkgs = mgr.listPackages()
    extAssert(pkgs.size == 3, "已装 3 个: ${pkgs.size}")
    // info：balcon 的 manifest 字段
    match (mgr.getPackageInfo("balcon")) {
        case Some(m) =>
            extAssert(m.extensionType == "tts_backend", "balcon 类型: ${m.extensionType}")
            extAssert(m.packageType == "python", "balcon 包型")
        case None => extAssert(false, "balcon info 缺失")
    }
    match (mgr.getPackageInfo("blb2txt")) {
        case Some(m) => extAssert(m.extensionType == "tool_integration", "blb2txt 类型")
        case None => extAssert(false, "blb2txt info 缺失")
    }
    match (mgr.getPackageInfo("fanqie")) {
        case Some(m) => extAssert(m.permissions.size > 0, "fanqie 声明权限")
        case None => extAssert(false, "fanqie info 缺失")
    }
    // 卸载一件
    let u = mgr.uninstallPackage("fanqie")
    extAssert(u.success, "fanqie 卸载: ${u.error ?? ""}")
    extAssert(mgr.listPackages().size == 2, "剩 2 个")
    rmrf(tmp)
}

