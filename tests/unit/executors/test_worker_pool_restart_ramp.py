"""SRT 序号连续 + WorkerPool 重复 start() 预热重置回归测试。"""

from __future__ import annotations

import asyncio

from src.engines.segment_timeline import BoundaryCue, SegmentTimeline
from src.executors.tts_worker_pool import RampUpController, WorkerPool

_TICK = 10_000_000


def test_get_srt_skips_blank_cues_without_index_gaps() -> None:
    tl = SegmentTimeline()
    tl.extend(
        [
            BoundaryCue(0, _TICK, "甲。"),
            BoundaryCue(_TICK, 2 * _TICK, "   "),
            BoundaryCue(2 * _TICK, 3 * _TICK, "乙。"),
        ]
    )
    srt = tl.get_srt()
    assert "甲。" in srt and "乙。" in srt
    assert "\n1\n" in "\n" + srt.replace("\r\n", "\n")
    assert "2\n" in srt
    assert "\n3\n" not in "\n" + srt.replace("\r\n", "\n")


async def _noop_processor(task, worker_id, progress_handler=None) -> None:
    task.status = "completed"


def test_worker_pool_restart_resets_ramp_up_state() -> None:
    async def drive() -> tuple[int, int]:
        pool = WorkerPool(
            concurrency=4,
            processor=_noop_processor,
            ramp_up_controller=RampUpController(target_concurrency=4, duration=60.0),
        )
        await pool.start(None)
        # 模拟第一批已预热完成（信号量已回满、许可全部释放）
        pool.semaphore = asyncio.Semaphore(4)
        pool._ramp_up_released = 3
        await pool.shutdown()

        await pool.start(None)
        try:
            return pool._ramp_up_released, pool.semaphore._value
        finally:
            await pool.shutdown()

    released, sem_value = asyncio.run(drive())
    assert released == 0
    assert sem_value == 1
