"""隔离（quarantine）重试持久化回归测试。

对应 2026-12-18 审计 P0：
- 未到期隔离任务默认 delay=300s，批次末尾 ``_drain_quarantine`` 不再是空操作
  后永久丢失：任务标记为 ``quarantined`` 并写入检查点，下次 ``--resume`` 时
  ``_resume_from_checkpoint`` 将其按 pending 重新入队。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from src.config.presets import get_preset
from src.executors.checkpoint import CheckpointManager, make_task_id
from src.executors.quarantine import QuarantineQueue
from src.executors.tts_executor import TTSExecutor, TTSTask


class _FakePool:
    def __init__(self) -> None:
        self.enqueued: list[str] = []

    async def enqueue(self, task) -> None:
        self.enqueued.append(task.id)

    async def wait_all(self) -> None:
        return None


def _task(tmp_path: Path, task_id: str = "t1", status: str = "pending") -> TTSTask:
    input_file = tmp_path / "in.txt"
    input_file.write_text("甲", encoding="utf-8")
    return TTSTask(
        id=task_id,
        input_file=input_file,
        output_file=tmp_path / "out.mp3",
        voice="v",
        text_len=1,
        status=status,
        attempts=3,
    )


def test_failure_enters_quarantine_as_quarantined_status(tmp_path: Path) -> None:
    ex = TTSExecutor(get_preset("balanced"))
    ex._quarantine_queue = QuarantineQueue(delay=300.0)
    task = _task(tmp_path)
    asyncio.run(ex._handle_task_failure(task, "boom", None, task.attempts))

    assert task.status == "quarantined"
    assert ex._quarantine_queue.get_task("t1") is not None


def test_drain_quarantine_does_not_block_on_default_delay(tmp_path: Path) -> None:
    ex = TTSExecutor(get_preset("balanced"))
    pool = _FakePool()
    ex._worker_pool = pool
    ex._quarantine_queue = QuarantineQueue(delay=300.0)
    task = _task(tmp_path)
    ex._tasks[task.id] = task
    ex._quarantine_queue.add_quarantine(
        task_id=task.id,
        task_data={
            "input_file": str(task.input_file),
            "output_file": str(task.output_file),
            "voice": "v",
            "text_len": 1,
        },
        failure_count=3,
        total_tasks=1,
    )

    async def drive() -> None:
        # 默认 delay=300s：不得原地等待，应立刻返回
        await asyncio.wait_for(ex._drain_quarantine(None), timeout=1.0)

    asyncio.run(drive())
    assert pool.enqueued == []
    assert ex._quarantine_queue.get_task(task.id) is not None


def test_resume_reenqueues_quarantined_task(tmp_path: Path) -> None:
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    input_file = input_dir / "a.txt"
    input_file.write_text("第一章", encoding="utf-8")

    ckpt_path = tmp_path / "ckpt.json"
    manager = CheckpointManager(ckpt_path)
    tasks = {
        "stale-key": TTSTask(
            id="stale-key",
            input_file=input_file,
            output_file=output_dir / "a.mp3",
            voice="v",
            text_len=3,
            status="quarantined",
            attempts=3,
            error="boom",
        )
    }
    manager.create_checkpoint(input_dir, output_dir, "v", tasks)
    manager.save()

    ex = TTSExecutor(get_preset("balanced"))
    ex.enable_checkpoint(ckpt_path)
    pool = _FakePool()
    ex._worker_pool = pool

    assert asyncio.run(ex._resume_from_checkpoint(None)) is True

    tid = make_task_id(input_file, "v")
    assert pool.enqueued == [tid]
    restored = ex._tasks[tid]
    assert restored.status == "pending"
    assert restored.error == "boom"
