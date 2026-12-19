"""第二批性能优化回归测试（task_id / 熔断器无跨线程跳 / 合并回退 O(N)）。"""

from __future__ import annotations

import asyncio
import wave
from pathlib import Path

from src.executors.checkpoint import make_task_id
from src.executors.merger import AudioMerger
from src.reliability.circuit import CircuitBreaker, CircuitBreakerConfig


def test_make_task_id_matches_absolute_path_form(tmp_path: Path):
    f = tmp_path / "novel.txt"
    f.write_text("x", encoding="utf-8")
    rel = f.relative_to(Path.cwd()) if f.is_relative_to(Path.cwd()) else None
    expected = make_task_id(str(f.absolute()), "voice")
    assert make_task_id(f, "voice") == expected
    if rel is not None:
        assert make_task_id(rel, "voice") == expected
    assert make_task_id(f, "other") != expected


def test_circuit_breaker_call_runs_without_creating_dedicated_loop():
    cb = CircuitBreaker("perf-no-hop", CircuitBreakerConfig())

    async def ok():
        return 42

    async def run():
        results = []
        for _ in range(20):
            results.append(await cb.call(ok))
        return results

    assert asyncio.run(run()) == [42] * 20
    # 异步热路径不应触发专用后台事件循环/线程创建
    assert cb._sync_loop is None
    assert cb.get_stats().successful_calls == 20

    # 同步桥接仍可用（此时才惰性创建后台 loop）
    assert cb.call_sync(ok) == 42
    assert cb._sync_loop is not None


def test_circuit_breaker_cross_thread_calls_stay_consistent():
    import threading

    cb = CircuitBreaker(
        "perf-threads",
        CircuitBreakerConfig(failure_threshold=1000, minimum_calls=100000),
    )

    async def ok():
        return 1

    errors: list[BaseException] = []

    def worker():
        try:
            async def _run():
                for _ in range(50):
                    assert await cb.call(ok) == 1

            asyncio.run(_run())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert cb.get_stats().successful_calls == 200


def _write_wav(path: Path, ms: int, rate: int = 8000) -> None:
    frames = int(rate * ms / 1000)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x01" * frames)


def test_merger_fallback_concat_duration_and_count(tmp_path: Path):
    f1 = tmp_path / "a.wav"
    f2 = tmp_path / "b.wav"
    _write_wav(f1, 300)
    _write_wav(f2, 200)
    out = tmp_path / "merged.wav"

    merger = AudioMerger(silence_ms=100)
    result = merger.merge([f1, f2], out, normalize=False)

    assert result.success is True
    assert result.file_count == 2
    assert out.exists() and out.stat().st_size > 0
    # 300 + 100 + 200 = 600 ms
    assert abs(result.duration_seconds - 0.6) < 0.02


def test_merger_fallback_normalized_volume(tmp_path: Path):
    f1 = tmp_path / "a.wav"
    f2 = tmp_path / "b.wav"
    _write_wav(f1, 200)
    _write_wav(f2, 200)
    out = tmp_path / "norm.wav"

    result = AudioMerger(silence_ms=0).merge([f1, f2], out, normalize=True)
    assert result.success is True
    assert result.file_count == 2
    assert abs(result.duration_seconds - 0.4) < 0.02
