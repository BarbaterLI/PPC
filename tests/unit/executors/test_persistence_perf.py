"""检查点/磁盘缓存/段日志/临时段缓存落盘优化回归测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from src.cache.disk import DiskCache, _is_within
from src.config import PPCConfig
from src.engines.segment_journal import JOURNAL_LOG_NAME, SegmentJournal
from src.engines.tts_engine import TTSEngine
from src.executors.checkpoint import CheckpointManager
from src.executors.tts_executor import TTSExecutor
from src.reliability import ExecutionResult

# ---------------------------------------------------------------------------
# 检查点
# ---------------------------------------------------------------------------


def _fake_task(i: int, input_dir: Path, output_dir: Path):
    return SimpleNamespace(
        input_file=input_dir / f"c{i:02d}.txt",
        output_file=output_dir / f"c{i:02d}.mp3",
        voice="voice",
        text_len=100,
        status="pending",
        attempts=0,
        error=None,
        created_at=0.0,
        no_audio_retries=0,
    )


def test_checkpoint_payload_compact_and_roundtrip(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    tasks = {f"id{i}": _fake_task(i, in_dir, out_dir) for i in range(30)}
    ckpt_path = tmp_path / "ckpt.json"
    mgr = CheckpointManager(ckpt_path)
    mgr.create_checkpoint(in_dir, out_dir, "voice", tasks)

    payload = mgr.build_payload()
    assert payload is not None
    assert mgr.save_payload(payload) is True

    raw = ckpt_path.read_text(encoding="utf-8")
    assert json.loads(raw)["total_tasks"] == 30
    # 紧凑 JSON：无 indent 产生的换行/多余空白
    assert "\n" not in raw
    assert '": ' not in raw

    loaded = CheckpointManager(ckpt_path).load()
    assert loaded is not None
    assert loaded.total_tasks == 30
    assert set(loaded.tasks) == set(tasks)
    assert loaded.tasks["id3"].input_file == str(in_dir / "c03.txt")

    # 旧 save() API 兼容
    assert mgr.save() is True


def test_effective_checkpoint_interval_scales_with_task_count():
    ex = TTSExecutor(PPCConfig())
    ex._tasks = {}  # type: ignore[assignment]
    assert ex._effective_checkpoint_interval() == 5
    ex._tasks = {str(i): None for i in range(300)}  # type: ignore[assignment]
    assert ex._effective_checkpoint_interval() == 6
    ex._tasks = {str(i): None for i in range(2000)}  # type: ignore[assignment]
    assert ex._effective_checkpoint_interval() == 40


def test_save_checkpoint_if_needed_uses_adaptive_interval_and_skips_busy():
    ex = TTSExecutor(PPCConfig())
    ex._tasks = {str(i): None for i in range(2000)}  # type: ignore[assignment]
    ex._checkpoint_manager = object()  # type: ignore[assignment]

    calls = {"n": 0}

    async def fake_save() -> bool:
        calls["n"] += 1
        return True

    ex._save_checkpoint = fake_save  # type: ignore[assignment]
    for _ in range(39):
        asyncio.run(ex._save_checkpoint_if_needed())
    assert calls["n"] == 0
    asyncio.run(ex._save_checkpoint_if_needed())
    assert calls["n"] == 1
    assert ex._tasks_since_checkpoint == 0

    # 正在后台保存时跳过并发保存
    ex2 = TTSExecutor(PPCConfig())
    ex2._checkpoint_manager = object()  # type: ignore[assignment]
    ex2._checkpoint_saving = True
    assert asyncio.run(ex2._save_checkpoint()) is False


# ---------------------------------------------------------------------------
# 磁盘缓存元数据
# ---------------------------------------------------------------------------


def test_is_within_string_prefix_boundaries(tmp_path: Path):
    root = tmp_path / "cache"
    root.mkdir()
    assert _is_within(root / "a.bin", root) is True
    assert _is_within(root, root) is True
    assert _is_within(root / ".." / "evil.bin", root) is False
    assert _is_within(tmp_path / "cache2" / "a.bin", root) is False


def test_disk_cache_get_does_not_mark_metadata_dirty(tmp_path: Path):
    cache_dir = tmp_path / "disk"
    cache = DiskCache(str(cache_dir), metadata_save_interval=3600.0)
    assert cache.set("k1", b"data") is True
    # 新条目 dirty，但未到时间间隔 → 不落盘
    meta = cache_dir / "metadata.json"
    assert not meta.exists()
    # 多次 get 不应触发保存（旧实现每 10 次操作整表重写 + fsync）
    cache._metadata_dirty = False
    for _ in range(30):
        assert cache.get("k1") == b"data"
    assert not meta.exists()
    assert cache._metadata_dirty is False

    # flush 兜底落盘
    cache._metadata_dirty = True
    cache.flush()
    assert meta.exists()
    raw = meta.read_text(encoding="utf-8")
    assert "k1" in raw
    assert "\n" not in raw  # 紧凑 JSON

    # 重新加载后条目仍在
    reloaded = DiskCache(str(cache_dir))
    assert reloaded.get("k1") == b"data"


# ---------------------------------------------------------------------------
# SegmentJournal 句柄复用
# ---------------------------------------------------------------------------


def test_segment_journal_reuses_append_handle_and_closes(tmp_path: Path):
    journal = SegmentJournal.open(tmp_path)
    entries = []
    for i in range(1, 6):
        f = tmp_path / f"s{i}.mp3"
        f.write_bytes(b"audio" + bytes([i]))
        text = f"第{i}段"
        journal.record(i, f, text, voice="v", rate="+0%")
        entries.append((i, f, text))

    log_path = tmp_path / JOURNAL_LOG_NAME
    assert log_path.exists()
    assert log_path.read_text(encoding="utf-8").count("\n") == 5
    # 句柄保持打开（复用）直到 close / 新实例打开
    assert journal._log_handle is not None
    journal.close()
    assert journal._log_handle is None

    j2 = SegmentJournal.open(tmp_path)
    assert j2.count == 5
    for i, f, text in entries:
        assert j2.verify(i, f, text, voice="v", rate="+0%") is True


def test_segment_journal_open_closes_stale_handle(tmp_path: Path):
    j = SegmentJournal.open(tmp_path)
    f = tmp_path / "a.mp3"
    f.write_bytes(b"x")
    j.record(1, f, "文字")
    assert j._log_handle is not None

    j2 = SegmentJournal.open(tmp_path)
    assert j2.count == 1
    assert j._log_handle is None
    assert not (tmp_path / JOURNAL_LOG_NAME).exists()
    j2.close()


# ---------------------------------------------------------------------------
# 临时段不写 L2 缓存
# ---------------------------------------------------------------------------


def test_synthesize_segment_marks_skip_cache_store(tmp_path: Path):
    engine = TTSEngine(PPCConfig())
    cache_dir = tmp_path / ".cache" / "ch"
    cache_dir.mkdir(parents=True)
    captured: dict = {}

    async def fake_synthesize(text, output_path, **kwargs):
        captured.update(kwargs)
        output_path.write_bytes(b"ID3audio")
        return ExecutionResult.ok(output_path)

    engine.synthesize = fake_synthesize  # type: ignore[assignment]

    async def _run():
        try:
            return await engine._synthesize_segment(
                1, "一段文字", cache_dir=cache_dir, disable_timeout=True, progress_handler=None
            )
        finally:
            await engine.cleanup()

    idx, result = asyncio.run(_run())
    assert idx == 1 and result.success
    assert captured.get("_skip_cache_store") is True
