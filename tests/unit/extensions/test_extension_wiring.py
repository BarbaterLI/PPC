"""扩展系统接线回归测试。

背景：``ExtensionType`` 的 12 种类型里只有 ``TOOL_INTEGRATION`` /
``TTS_BACKEND`` 有生产消费者，其余 10 种的接口早已定义、``get_*`` 取用方法
也已存在，但宿主里**零调用**——扩展加载成功后永远不生效（静默失败）。
``before_execute`` / ``after_execute`` 钩子同样从未被调用。

本文件锁住接线后的行为：
* 无扩展时各接线点为空操作，宿主行为与接线前一致；
* 有扩展时扩展真正接管对应能力；
* 扩展抛异常时一律降级回内置实现，不阻断主流程。
"""

from __future__ import annotations

import asyncio

import pytest

from src.extensions.base.interfaces.text import SplitSegment

# ---------------------------------------------------------------------------
# 测试替身
# ---------------------------------------------------------------------------


class FakeExt:
    """最小扩展替身：带 _context（钩子用）与 get_name。"""

    def __init__(self, name: str, *, hooks: dict | None = None) -> None:
        self._name = name
        self._context = object()
        self.hook_calls: list[tuple[str, tuple]] = []
        self._hooks = hooks or {}

    def get_name(self) -> str:
        return self._name

    async def before_execute(self, context) -> None:
        self.hook_calls.append(("before_execute", (context,)))

    async def after_execute(self, context, result) -> None:
        self.hook_calls.append(("after_execute", (context, result)))

    async def on_error(self, context, error) -> None:
        self.hook_calls.append(("on_error", (context, error)))


class Preprocessor(FakeExt):
    def __init__(self, name="pre", suffix="[PRE]", *, fail=False) -> None:
        super().__init__(name)
        self.suffix = suffix
        self.fail = fail

    def process(self, text, context):
        if self.fail:
            raise RuntimeError("pre boom")
        return text + self.suffix


class Postprocessor(FakeExt):
    def __init__(self, name="post", *, fail=False, empty=False) -> None:
        super().__init__(name)
        self.fail = fail
        self.empty = empty

    def process(self, segments, context):
        if self.fail:
            raise RuntimeError("post boom")
        if self.empty:
            return []
        return segments + [SplitSegment(index=99, title="新增", content="x", start_pos=0, end_pos=1)]


class MetadataProvider(FakeExt):
    def __init__(self, data=None, *, fail=False) -> None:
        super().__init__("meta")
        self.data = data if data is not None else {"author": "测试"}
        self.fail = fail

    def get_metadata(self, content):
        if self.fail:
            raise RuntimeError("meta boom")
        return self.data


class SplitStrategy(FakeExt):
    def __init__(self, segments=None, *, fail=False, empty=False) -> None:
        super().__init__("split_strategy")
        self._segments = segments
        self.fail = fail
        self.empty = empty

    def split(self, content, options):
        if self.fail:
            raise RuntimeError("split boom")
        if self.empty:
            return []
        if self._segments is not None:
            return self._segments
        mid = len(content) // 2
        return [
            SplitSegment(index=0, title="A", content=content[:mid], start_pos=0, end_pos=mid),
            SplitSegment(index=1, title="B", content=content[mid:], start_pos=mid, end_pos=len(content)),
        ]


# ---------------------------------------------------------------------------
# 桥接层
# ---------------------------------------------------------------------------


def test_bridge_returns_empty_when_no_extensions(monkeypatch):
    """无扩展时返回空列表，宿主行为不变。"""
    import src.extensions.active as active

    active.reset_active_extensions()
    monkeypatch.setattr(active, "_full_attempted", True, raising=False)
    monkeypatch.setattr(active, "_loader", None, raising=False)

    assert active.get_active_extensions(active.get_extension_type("split_strategy")) == []


def test_bridge_respects_disabled_config(monkeypatch):
    """extensions.enabled=false 时不得加载扩展。"""
    import src.extensions.active as active

    active.reset_active_extensions()
    monkeypatch.setattr(active, "_gate", lambda: (False, "extensions.enabled=false"))

    assert active.load_active_extensions_sync() is None


def test_bridge_unknown_type_returns_none():
    from src.extensions.active import get_extension_type

    assert get_extension_type("not_a_real_type") is None
    assert get_extension_type("split_strategy") is not None


def test_loader_failure_degrades_to_none(monkeypatch):
    """加载抛异常时降级为「无扩展」，不向上抛。"""
    import src.extensions.active as active

    active.reset_active_extensions()
    monkeypatch.setattr(active, "_gate", lambda: (True, ""))

    class BoomLoader:
        async def load_all_extensions(self):
            raise RuntimeError("load boom")

    monkeypatch.setattr(active, "_build_loader", lambda: BoomLoader())

    assert asyncio.run(active.load_active_extensions()) is None


# ---------------------------------------------------------------------------
# 文本类接线
# ---------------------------------------------------------------------------


def test_preprocessor_applied(monkeypatch):
    import src.executors.splitter_extensions as se

    monkeypatch.setattr(se, "_active", lambda name: [Preprocessor()] if name == "text_preprocessor" else [])
    assert se.apply_text_preprocessors("abc", {}) == "abc[PRE]"


def test_preprocessor_failure_skipped(monkeypatch):
    """预处理器抛异常时跳过它，保留原文，不阻断切分。"""
    import src.executors.splitter_extensions as se

    monkeypatch.setattr(
        se, "_active", lambda name: [Preprocessor(fail=True), Preprocessor("pre2", "[OK]")]
        if name == "text_preprocessor" else []
    )
    assert se.apply_text_preprocessors("abc", {}) == "abc[OK]"


def test_no_preprocessor_is_noop(monkeypatch):
    """无预处理器时内容逐字节不变。"""
    import src.executors.splitter_extensions as se

    monkeypatch.setattr(se, "_active", lambda name: [])
    content = "第一章\n正文\n"
    assert se.apply_text_preprocessors(content, {}) == content


def test_split_strategy_takes_over(monkeypatch):
    import src.executors.splitter_extensions as se

    monkeypatch.setattr(se, "_active", lambda name: [SplitStrategy()] if name == "split_strategy" else [])
    chapters = se.apply_split_strategy("0123456789", {})

    assert chapters is not None
    assert [c.title for c in chapters] == ["A", "B"]


def test_split_strategy_failure_falls_back(monkeypatch):
    """策略抛异常时返回 None，调用方走内置切分。"""
    import src.executors.splitter_extensions as se

    monkeypatch.setattr(se, "_active", lambda name: [SplitStrategy(fail=True)] if name == "split_strategy" else [])
    assert se.apply_split_strategy("abc", {}) is None


def test_split_strategy_empty_falls_back(monkeypatch):
    """策略返回空列表时同样回退内置切分（宁可内置，不可切出空结果）。"""
    import src.executors.splitter_extensions as se

    monkeypatch.setattr(se, "_active", lambda name: [SplitStrategy(empty=True)] if name == "split_strategy" else [])
    assert se.apply_split_strategy("abc", {}) is None


def test_no_split_strategy_returns_none(monkeypatch):
    import src.executors.splitter_extensions as se

    monkeypatch.setattr(se, "_active", lambda name: [])
    assert se.apply_split_strategy("abc", {}) is None


def test_postprocessor_applied(monkeypatch):
    import src.executors.splitter_extensions as se
    from src.executors.chapter_types import ChapterInfo

    monkeypatch.setattr(se, "_active", lambda name: [Postprocessor()] if name == "text_postprocessor" else [])
    chapters = [ChapterInfo(index=1, title="原", start_line=0, end_line=1, content="x")]
    result = se.apply_text_postprocessors(chapters, "x")

    assert len(result) == 2
    assert result[-1].title == "新增"


def test_postprocessor_empty_result_ignored(monkeypatch):
    """后处理器返回空列表时忽略（防止把切分结果清空）。"""
    import src.executors.splitter_extensions as se
    from src.executors.chapter_types import ChapterInfo

    monkeypatch.setattr(se, "_active", lambda name: [Postprocessor(empty=True)] if name == "text_postprocessor" else [])
    chapters = [ChapterInfo(index=1, title="原", start_line=0, end_line=1, content="x")]
    assert se.apply_text_postprocessors(chapters, "x") == chapters


def test_metadata_merged(monkeypatch):
    import src.executors.splitter_extensions as se

    monkeypatch.setattr(
        se, "_active", lambda name: [MetadataProvider({"a": 1}), MetadataProvider({"b": 2})]
        if name == "metadata_provider" else []
    )
    assert se.collect_metadata("x") == {"a": 1, "b": 2}


def test_metadata_failure_skipped(monkeypatch):
    import src.executors.splitter_extensions as se

    monkeypatch.setattr(
        se, "_active", lambda name: [MetadataProvider(fail=True), MetadataProvider({"b": 2})]
        if name == "metadata_provider" else []
    )
    assert se.collect_metadata("x") == {"b": 2}


# ---------------------------------------------------------------------------
# 钩子派发
# ---------------------------------------------------------------------------


def test_hooks_fire_around_sync_invocation():
    from src.extensions.active import invoke_with_hooks

    ext = FakeExt("h")
    result = invoke_with_hooks(ext, lambda x: x * 2, 21)

    assert result == 42
    assert [name for name, _ in ext.hook_calls] == ["before_execute", "after_execute"]


def test_hooks_fire_around_async_invocation():
    from src.extensions.active import ainvoke_with_hooks

    ext = FakeExt("h")

    async def coro(x):
        return x + 1

    result = asyncio.run(ainvoke_with_hooks(ext, coro, 1))

    assert result == 2
    assert [name for name, _ in ext.hook_calls] == ["before_execute", "after_execute"]


def test_on_error_hook_fires_and_exception_propagates():
    from src.extensions.active import invoke_with_hooks

    ext = FakeExt("h")

    def boom():
        raise ValueError("x")

    with pytest.raises(ValueError):
        invoke_with_hooks(ext, boom)

    assert [name for name, _ in ext.hook_calls] == ["before_execute", "on_error"]


def test_hook_failure_does_not_break_invocation():
    """钩子自己抛异常时不得影响能力调用的返回值。"""
    from src.extensions.active import invoke_with_hooks

    class BadHook(FakeExt):
        async def before_execute(self, context):
            raise RuntimeError("hook boom")

    ext = BadHook("bad")
    assert invoke_with_hooks(ext, lambda: "ok") == "ok"


def test_extension_without_context_skips_hooks():
    """未注入 _context 的扩展不触发钩子，也不报错。"""
    from src.extensions.active import invoke_with_hooks

    class NoCtx:
        def get_name(self):
            return "noctx"

    assert invoke_with_hooks(NoCtx(), lambda: 7) == 7


# ---------------------------------------------------------------------------
# 分布式接线
# ---------------------------------------------------------------------------


class FakeScheduler:
    def __init__(self) -> None:
        self._custom_lb_strategy = None
        self._load_balancer = FakeBalancer()
        self._node_pool = FakeNodePool()
        self._extensions_wired = False


class FakeBalancer:
    def __init__(self) -> None:
        self.custom = None

    def set_custom_strategy(self, s):
        self.custom = s


class FakeChecker:
    def __init__(self) -> None:
        self.custom = None

    def set_custom_strategy(self, s):
        self.custom = s


class FakeNodePool:
    def __init__(self) -> None:
        self._health_checker = FakeChecker()


class LBStrategy(FakeExt):
    def __init__(self) -> None:
        super().__init__("lb")

    async def select_node(self, available_nodes, task_context=None):
        return available_nodes[0] if available_nodes else None


class HealthStrategy(FakeExt):
    def __init__(self) -> None:
        super().__init__("health")

    async def check_node_health(self, node):
        return True


def test_distributed_wiring_sets_all_strategies(monkeypatch):
    import src.distributed.extension_wiring as w

    async def fake_active(name):
        return {
            "load_balance_strategy": [LBStrategy()],
            "health_check_strategy": [HealthStrategy()],
        }.get(name, [])

    monkeypatch.setattr(w, "_active", fake_active)
    sched = FakeScheduler()
    asyncio.run(w.apply_distributed_extensions(sched))

    assert sched._load_balancer.custom is not None
    assert sched._node_pool._health_checker.custom is not None


def test_distributed_wiring_is_idempotent(monkeypatch):
    import src.distributed.extension_wiring as w

    calls = []

    async def fake_active(name):
        calls.append(name)
        return []

    monkeypatch.setattr(w, "_active", fake_active)
    sched = FakeScheduler()
    asyncio.run(w.apply_distributed_extensions(sched))
    first = list(calls)
    asyncio.run(w.apply_distributed_extensions(sched))

    assert len(first) == 5  # 五类分布式扩展各查询一次
    assert calls == first  # 第二次直接短路，不重复查询


def test_explicit_custom_lb_strategy_not_overridden(monkeypatch):
    """调用方显式传入的策略优先于扩展。"""
    import src.distributed.extension_wiring as w

    async def fake_active(name):
        return [LBStrategy()] if name == "load_balance_strategy" else []

    monkeypatch.setattr(w, "_active", fake_active)
    sched = FakeScheduler()
    explicit = LBStrategy()
    sched._custom_lb_strategy = explicit

    asyncio.run(w.apply_distributed_extensions(sched))
    assert sched._load_balancer.custom is None


def test_metrics_export_survives_single_failure(monkeypatch):
    import src.distributed.extension_wiring as w

    class BadExporter(FakeExt):
        async def export_metrics(self, data):
            raise RuntimeError("export boom")

    class GoodExporter(FakeExt):
        def __init__(self):
            super().__init__("good")
            self.seen = None

        async def export_metrics(self, data):
            self.seen = data
            return True

    good = GoodExporter()
    sched = FakeScheduler()
    sched._metrics_exporters = [BadExporter("bad"), good]

    asyncio.run(w.export_metrics(sched, {"total_tasks": 3}))
    assert good.seen == {"total_tasks": 3}


def test_metrics_export_noop_without_exporters():
    import src.distributed.extension_wiring as w

    sched = FakeScheduler()
    asyncio.run(w.export_metrics(sched, {"x": 1}))  # 不抛异常即通过
