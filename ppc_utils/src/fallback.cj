package ppc_utils

/*
 * 通用 fallback 链（用户需求落地：两个都可行的实现 → 运行时自动回退，而非静态二选一）。
 *
 * 设计约定：
 *  - 每一步返回 Option；None 视为「本步不可用」，继续下一步
 *  - 链的顺序 = 优先级：跨平台/零依赖的实现排前，重依赖/子进程/网络排后
 *  - 命中步名可透出用于诊断（--doctor / 日志），失败原因不吞异常（由各步
 *    自行 runCatching 归一为 None）
 *
 * 当前接入点（后续里程碑持续扩展）：
 *  - F-2 仓库根定位：PPC_ROOT 环境变量 → cwd 逐级向上
 *  - 编码探测链：UTF-8 → UTF-16 → GB 族（readTextAuto 的候选序列）
 * 注意：语义不等价的实现（如 iconv 的 gbk 接受 0x80→€ 而 Python 拒绝）
 * 不能做 fallback——黄金对拍以 Python 为准绳时只能二选一。
 */

/// 依次尝试，返回首个 Some；全部失败返回 None。
public func firstSome<T>(steps: Array<() -> Option<T>>): Option<T> {
    for (s in steps) {
        match (s()) {
            case Some(v) => return Some(v)
            case None => continue
        }
    }
    return None
}

/// 带 tracing 的版本：返回 (结果, 命中的步名)，便于诊断与测试断言。
public func firstSomeTraced<T>(steps: Array<(String, () -> Option<T>)>): Option<(T, String)> {
    for (s in steps) {
        match (s[1]()) {
            case Some(v) => return Some((v, s[0]))
            case None => continue
        }
    }
    return None
}
