package ppc_extensions

/*
 * 扩展标准目录（M5 / T5.1a）。
 *
 * 对齐 Python: src/extensions/_paths.py。
 * projectRoot 委托 ppc_utils.getProjectRoot（处理编译/源码两种运行形态）。
 */

import ppc_utils.getProjectRoot

public func projectRoot(): String {
    return getProjectRoot()
}

// 框架扩展源码目录（ppc-cj 内为包自身；保留对齐语义）
public func extensionsRoot(): String {
    return projectRoot() + "/src/extensions"
}

// 扩展数据根目录（extensions_data/）
public func defaultDataDir(): String {
    return projectRoot() + "/extensions_data"
}

// 默认日志目录（logs/）
public func defaultLogDir(): String {
    return projectRoot() + "/logs"
}

// 用户级扩展目录（extensions/，.ppcext 安装目的地）
public func defaultUserExtensionsDir(): String {
    return projectRoot() + "/extensions"
}
