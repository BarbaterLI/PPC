package ppc_extensions

/*
 * ppc_extensions：扩展体系（M5 / T5.1 + T5.2）。
 *
 * 对齐 Python: src/extensions/（7,719 行）。
 * 模块：
 *  - base.cj        基础类型/枚举/元数据/扩展基类/钩子
 *  - paths.cj       标准目录（project_root/extensions_data/logs）
 *  - manifest.cj    manifest.yml 清单（zip 与目录读取）
 *  - security.cj    审计日志（JSON 行）
 *  - discovery.cj   扩展发现 + 依赖拓扑排序
 *  - scanner.cj     安全扫描（风险评分/危险模式）
 *  - sandbox.cj     沙箱（权限校验/路径限制/代理）
 *  - lifecycle.cj   启用/禁用/卸载
 *  - loader.cj      扩展加载器（门面）
 *  - ipc.cj         IPC 协议（JSON 行 over stdio/socket）
 *  - process.cj     进程管理与资源监控
 *  - adapter.cj     executable/python 双类型适配器（fallback 原则）
 *  - pkgops.cj      .ppcext 安装/卸载/校验（事务目录）
 */
