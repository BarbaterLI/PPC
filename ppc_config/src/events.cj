package ppc_config
import std.collection.ArrayList
import std.sync.Mutex

/*
 * 配置变更事件（对齐 Python manager_notify / manager_state 的通知域）
 */

public struct ConfigChangeEvent {
    public let key: String // 点路径；"*" 表示整体（预设切换）
    public let oldValue: String
    public let newValue: String
    public let timestampMs: Int64
    public let source: String // manual | preset | patch | hot_update | migration
    public init(key: String, oldValue: String, newValue: String, timestampMs: Int64, source: String) {
        this.key = key
        this.oldValue = oldValue
        this.newValue = newValue
        this.timestampMs = timestampMs
        this.source = source
    }
}

public type ConfigChangeListener = (ConfigChangeEvent) -> Unit

/// 通知器：监听器注册 + 事件历史（环形缓冲 200 条）
public class ConfigNotifier {
    private let mtx = Mutex()
    private let listeners = ArrayList<(Int64, String, ConfigChangeListener)>() // (id, keyPattern, listener)
    private var nextId = 0
    private var history = ArrayList<ConfigChangeEvent>([])
    private static let HISTORY_LIMIT = 200
    private var version = 0

    public init() {}

    /// 注册监听器，返回监听器 id（用于 removeListener）
    public func addListener(keyPattern: String, listener: ConfigChangeListener): Int64 {
        synchronized (mtx) {
            nextId += 1
            listeners.add((nextId, keyPattern, listener))
            return nextId
        }
    }

    public func removeListener(id: Int64): Unit {
        synchronized (mtx) {
            var i = 0
            while (i < listeners.size) {
                if (listeners[i][0] == id) {
                    listeners.remove(at: i)
                } else {
                    i += 1
                }
            }
        }
    }

    public func record(event: ConfigChangeEvent): Unit {
        synchronized (mtx) {
            history.add(event)
            if (history.size > ConfigNotifier.HISTORY_LIMIT) {
                history.remove(at: 0)
            }
            version += 1
        }
    }

    /// 通知（异常监听器不中断其他监听器）
    public func notify(event: ConfigChangeEvent): Unit {
        var targets = ArrayList<ConfigChangeListener>([])
        synchronized (mtx) {
            for (p in listeners) {
                if (matchesPattern(p[1], event.key)) {
                    targets.add(p[2])
                }
            }
        }
        for (l in targets) {
            try {
                l(event)
            } catch (_: Exception) {
            }
        }
    }

    /// 通配："*" 匹配一切；前缀匹配 "tts.*"；精确匹配其余
    func matchesPattern(pattern: String, key: String): Bool {
        if (pattern == "*") {
            return true
        }
        if (pattern.endsWith(".*")) {
            return key.startsWith(pattern[0..pattern.size - 1])
        }
        return pattern == key
    }

    public func getHistory(limit!: Int64 = 50): ArrayList<ConfigChangeEvent> {
        synchronized (mtx) {
            let n = history.size
            let start = if (Int64(limit) >= n) { 0 } else { n - Int64(limit) }
            let out = ArrayList<ConfigChangeEvent>([])
            for (i in Int64(start)..Int64(n)) {
                out.add(history[i])
            }
            return out
        }
    }

    public func getVersion(): Int64 {
        synchronized (mtx) {
            return version
        }
    }
}
