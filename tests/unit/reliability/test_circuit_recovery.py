"""熔断器恢复期与敏感度回归测试。

覆盖两类实测缺陷（见 2026-12-16 转换任务诊断）：

1. `combined` 策略下「60s 窗口累计 5 次失败」绝对计数 OR 判定：15 并发批处理
   中约 15% 失败率就会开闸，全局 15 个 worker 一起停摆。
   → 改用 `error_rate` + `minimum_calls=100` 后，5 次跨文本偶发失败不再触发。
2. 半开恢复期：`half_open_canary_ratio=0.05` 把 `half_open_max_calls=3` 压成
   1 个探针；且 HALF_OPEN 被拒时 `retry_in_seconds()` 返回 0，被拒任务按 0 秒
   等待（2/4/8s 退避）反复撞 gate，烧光 `max_retries` 尝试预算变成永久失败。
   → 比例 >= 1.0 用满 max_calls；HALF_OPEN 返回正等待；熔断 gate 拒绝不占尝试预算。
3. NoAudioReceived（MUID/UA 被限）不计入全局熔断失败统计。
"""

import asyncio
import contextlib
from pathlib import Path
from unittest.mock import MagicMock

from src.config.schema import PPCConfig, ReliabilityConfig, RetryStrategyConfig, TTSConfig
from src.core.exceptions import ErrorCodes, NoAudioReceivedError
from src.executors.tts_executor import TTSExecutor, TTSTask
from src.reliability import CircuitBreakerError, ExecutionResult
from src.reliability.circuit import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitState,
    HalfOpenLimiter,
    TripStrategy,
)


def _run(coro):
    return asyncio.run(coro)


async def _no_sleep(_seconds):
    return None


# ---------------------------------------------------------------------------
# 1. 触发敏感度：15 并发下 5 次跨文本偶发失败不触发熔断
# ---------------------------------------------------------------------------

#: 模拟 15 并发 × 8 批 = 120 次调用；5 次失败散落在不同批次（非连续）。
_FAIL_INDICES = frozenset({17, 35, 52, 74, 96})


def _drive_15_concurrency(cb: CircuitBreaker, total: int = 120, batch: int = 15) -> None:
    counter = {"n": 0}

    async def one_call():
        idx = counter["n"]
        counter["n"] += 1
        if idx in _FAIL_INDICES:
            raise RuntimeError(f"upstream transient failure #{idx}")
        return "ok"

    async def runner():
        for _ in range(0, total, batch):
            await asyncio.gather(
                *(cb.call(one_call) for _ in range(batch)),
                return_exceptions=True,
            )

    _run(runner())


def test_five_sporadic_failures_under_15_concurrency_do_not_trip():
    """新配置（error_rate + minimum_calls=100）：120 次调用 5 次失败不熔断。"""
    cfg = CircuitBreakerConfig(
        trip_strategy=TripStrategy.ERROR_RATE,
        failure_threshold=50,
        failure_rate_threshold=0.5,
        minimum_calls=100,
        consecutive_failure_threshold=5,
        timeout=30.0,
        sliding_window_seconds=60.0,
        half_open_max_calls=10,
        half_open_canary_ratio=1.0,
    )
    cb = CircuitBreaker("tts-test-rate", cfg)

    _drive_15_concurrency(cb)

    assert cb.state == CircuitState.CLOSED
    assert cb.stats.total_calls == 120
    assert cb.stats.failed_calls == len(_FAIL_INDICES)
    assert cb.stats.rejected_calls == 0


def test_legacy_combined_config_trips_on_same_sporadic_failures():
    """对照：旧配置（combined + failure_threshold=5 / minimum_calls=10）同样样本会开闸。"""
    cfg = CircuitBreakerConfig(
        trip_strategy=TripStrategy.COMBINED,
        failure_threshold=5,
        failure_rate_threshold=0.5,
        minimum_calls=10,
        consecutive_failure_threshold=5,
        timeout=60.0,
        sliding_window_seconds=60.0,
        half_open_max_calls=3,
        half_open_canary_ratio=0.05,
    )
    cb = CircuitBreaker("tts-test-combined", cfg)

    _drive_15_concurrency(cb)

    assert cb.state == CircuitState.OPEN
    assert cb.stats.failed_calls == len(_FAIL_INDICES)


# ---------------------------------------------------------------------------
# 2. 半开恢复：容量对齐并发 + HALF_OPEN 正等待
# ---------------------------------------------------------------------------


def test_canary_ratio_one_uses_full_half_open_capacity():
    lim = HalfOpenLimiter(max_calls=10, canary_ratio=1.0)

    assert lim.window_limit() == 10
    assert lim.is_canary_limited is False

    async def run():
        allowed = [await lim.acquire() for _ in range(10)]
        blocked = await lim.acquire()
        return allowed, blocked

    allowed, blocked = _run(run())
    assert all(allowed)
    assert blocked is False


def test_canary_ratio_005_old_bug_still_one_probe():
    """旧默认 0.05 × 3 → 1 个探针；新代码用 is_canary_limited 正确标记。"""
    lim = HalfOpenLimiter(max_calls=3, canary_ratio=0.05)
    assert lim.window_limit() == 1
    assert lim.is_canary_limited is True


def test_half_open_breaker_allows_10_probe_slots_concurrently():
    cfg = CircuitBreakerConfig(
        trip_strategy=TripStrategy.CONSECUTIVE_FAILURES,
        consecutive_failure_threshold=1,
        timeout=0.0,
        half_open_max_calls=10,
        half_open_canary_ratio=1.0,
    )
    cb = CircuitBreaker("tts-test-halfopen-capacity", cfg)

    async def boom():
        raise RuntimeError("boom")

    with contextlib.suppress(RuntimeError):
        _run(cb.call(boom))
    assert cb.state == CircuitState.OPEN

    async def run():
        await cb._transition_to(CircuitState.HALF_OPEN)
        gate_results = [await cb._gate() for _ in range(11)]
        return gate_results

    results = _run(run())
    allowed_flags = [r[0] for r in results]
    assert allowed_flags == [True] * 10 + [False]
    # 第 11 个是并发上限拒绝（非金丝雀配额裁剪）
    assert results[10][1] is False
    assert cb.stats.canary_allowed == 10
    assert cb.stats.rejected_calls == 1
    assert cb.stats.canary_rejected == 0


def test_retry_in_seconds_half_open_returns_positive_wait():
    cfg = CircuitBreakerConfig(
        trip_strategy=TripStrategy.CONSECUTIVE_FAILURES,
        consecutive_failure_threshold=1,
        timeout=30.0,
        half_open_max_calls=1,
        half_open_canary_ratio=1.0,
    )
    cb = CircuitBreaker("tts-test-halfopen-wait", cfg)

    async def run():
        await cb._transition_to(CircuitState.HALF_OPEN)
        return cb.retry_in_seconds()

    wait = _run(run())
    assert wait >= 1.0
    assert wait <= cfg.timeout


def test_half_open_rejected_task_gets_positive_delay_from_executor():
    """HALF_OPEN 时 ``_breaker_recovery_delay`` 必须返回正等待，而非 0。"""

    class _Breaker:
        def is_open(self):
            return False

        def is_half_open(self):
            return True

        def retry_in_seconds(self):
            return 3.0

    class _Engine:
        circuit_breaker = _Breaker()

    executor = TTSExecutor(
        PPCConfig(
            tts=TTSConfig(),
            reliability=ReliabilityConfig(
                tts_retry=RetryStrategyConfig(max_retries=2, base_delay=0.1, max_delay=1.0)
            ),
        )
    )
    executor._engine = _Engine()  # type: ignore[assignment]

    assert executor._breaker_recovery_delay() == 3.0


# ---------------------------------------------------------------------------
# 3. 熔断拒绝不消耗重试预算
# ---------------------------------------------------------------------------


def _make_executor(max_retries: int = 3) -> TTSExecutor:
    cfg = PPCConfig(
        tts=TTSConfig(),
        reliability=ReliabilityConfig(
            tts_retry=RetryStrategyConfig(max_retries=max_retries, base_delay=0.1, max_delay=1.0)
        ),
    )
    return TTSExecutor(cfg)


def _install_sequence_execute(executor, sequence: list[object], calls: dict):
    """按 sequence 依次返回结果；元素为 Exception 实例时抛出。"""

    async def fake_execute(*_a, **_k):
        result = sequence[calls["n"]]
        calls["n"] += 1
        if isinstance(result, BaseException):
            raise result
        return result

    executor.execute = fake_execute  # type: ignore[assignment]


def test_breaker_rejections_do_not_consume_retry_budget(monkeypatch):
    """连续 5 次 TTS_CIRCUIT_OPEN 不占尝试预算：随后成功时 attempts 仍为 1。"""
    executor = _make_executor(max_retries=3)
    rej = ExecutionResult.fail(error="熔断器 tts 开启", error_code=ErrorCodes.TTS_CIRCUIT_OPEN.value)
    sequence = [rej, rej, rej, rej, rej, ExecutionResult.ok(Path("ok.mp3"))]
    calls = {"n": 0}
    _install_sequence_execute(executor, sequence, calls)
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(executor, "_breaker_recovery_delay", lambda: 0.01)

    task = TTSTask(id="t-dedup", input_file=Path("a.txt"), output_file=Path("a.mp3"), text_len=10)
    progress = MagicMock()
    _run(executor._execute_task_with_retry(task, "w0", progress))

    assert task.status == "completed"
    assert task.attempts == 1
    assert calls["n"] == 6  # 5 次熔断挡回 + 1 次真正成功
    assert executor.total_retries == 0


def test_breaker_rejected_then_real_failures_still_get_full_budget(monkeypatch):
    """恢复后仍有完整 max_retries 预算（4 次真实尝试）。"""
    executor = _make_executor(max_retries=3)
    rej = ExecutionResult.fail(error="熔断器 tts 开启", error_code=ErrorCodes.TTS_CIRCUIT_OPEN.value)
    fail = ExecutionResult.fail(error="timeout", error_code=ErrorCodes.TTS_TRANSIENT_FAILED.value)
    sequence = [rej, rej, fail, fail, fail, fail]
    calls = {"n": 0}
    _install_sequence_execute(executor, sequence, calls)
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(executor, "_breaker_recovery_delay", lambda: 0.01)

    task = TTSTask(id="t-budget", input_file=Path("b.txt"), output_file=Path("b.mp3"), text_len=10)
    progress = MagicMock()
    _run(executor._execute_task_with_retry(task, "w0", progress))

    assert task.status == "failed"
    assert calls["n"] == 6  # 2 次熔断挡回 + 4 次真实尝试(1+3)
    assert task.attempts == 4


def test_breaker_exception_from_execute_does_not_consume_budget(monkeypatch):
    executor = _make_executor(max_retries=2)
    err = CircuitBreakerError("open", breaker_name="tts", state="open")
    sequence = [err, err, err, ExecutionResult.ok(Path("ok.mp3"))]
    calls = {"n": 0}
    _install_sequence_execute(executor, sequence, calls)
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(executor, "_breaker_recovery_delay", lambda: 0.01)

    task = TTSTask(id="t-exc", input_file=Path("c.txt"), output_file=Path("c.mp3"), text_len=10)
    _run(executor._execute_task_with_retry(task, "w0", MagicMock()))

    assert task.status == "completed"
    assert task.attempts == 1
    assert calls["n"] == 4


def test_breaker_deferrals_are_bounded(monkeypatch):
    """熔断一直不恢复时，挡回次数有独立上限，最终落为 failed。"""
    executor = _make_executor(max_retries=1)
    rej = ExecutionResult.fail(error="熔断器 tts 开启", error_code=ErrorCodes.TTS_CIRCUIT_OPEN.value)
    sequence = [rej] * (TTSExecutor._MAX_BREAKER_DEFERRALS + 5)
    calls = {"n": 0}
    _install_sequence_execute(executor, sequence, calls)
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(executor, "_breaker_recovery_delay", lambda: 0.01)

    task = TTSTask(id="t-bound", input_file=Path("d.txt"), output_file=Path("d.mp3"), text_len=10)
    _run(executor._execute_task_with_retry(task, "w0", MagicMock()))

    assert task.status == "failed"
    assert calls["n"] == TTSExecutor._MAX_BREAKER_DEFERRALS + 1
    assert "熔断器" in (task.error or "")


# ---------------------------------------------------------------------------
# 4. NoAudioReceived 不计入全局熔断失败统计
# ---------------------------------------------------------------------------


def test_no_audio_received_excluded_from_circuit_breaker():
    cfg = CircuitBreakerConfig(
        trip_strategy=TripStrategy.CONSECUTIVE_FAILURES,
        consecutive_failure_threshold=2,
        timeout=30.0,
    )
    cb = CircuitBreaker("tts-test-no-audio", cfg)
    cb.exclude_exceptions(NoAudioReceivedError)

    async def no_audio():
        raise NoAudioReceivedError("no audio")

    async def run():
        for _ in range(6):  # 超过 consecutive_failure_threshold=2 与 failure_threshold 默认 5
            with contextlib.suppress(NoAudioReceivedError):
                await cb.call(no_audio)
        return cb.state

    state = _run(run())
    assert state == CircuitState.CLOSED
    assert cb.stats.failed_calls == 0
    assert cb.stats.total_calls == 0


def test_engine_registers_no_audio_exclusion():
    cfg = PPCConfig(
        tts=TTSConfig(),
        reliability=ReliabilityConfig(
            tts_retry=RetryStrategyConfig(max_retries=2, base_delay=0.1, max_delay=1.0)
        ),
    )

    class _Client:
        async def cleanup(self):
            return None

    from src.engines.tts_engine import TTSEngine

    engine = TTSEngine(cfg, edge_client=_Client(), cache=None)
    assert NoAudioReceivedError in engine.circuit_breaker._excluded_exceptions


def test_circuit_config_schema_accepts_production_values():
    """新配置值必须通过 schema 校验（failure_threshold=50 超过旧上限 20）。"""
    from src.config.schemas.reliability import CircuitBreakerConfig as SchemaCircuitConfig

    c = SchemaCircuitConfig(
        trip_strategy="error_rate",
        failure_threshold=50,
        failure_rate_threshold=0.5,
        minimum_calls=100,
        half_open_max_calls=10,
        half_open_canary_ratio=1.0,
        success_threshold=2,
        timeout_seconds=30.0,
        window_seconds=60.0,
    )
    assert c.failure_threshold == 50
    assert c.trip_strategy == "error_rate"
    assert c.half_open_canary_ratio == 1.0
