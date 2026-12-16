"""batch 重读已分批目录 + 解散批次回归测试。

覆盖：
- 曾 ``ppc batch`` 过的目录再次 batch/dry-run 时，既有 ``batches/batch_*``
  内文件也纳入读取（旧实现只扫顶层，误报"未找到音频文件"）；
- 重新分批（含新增文件 / 改批次大小）后旧空批次目录被清理；
- ``--unbatch`` 解散：文件移回源目录、清理空 batches 目录，dry-run 不动盘；
- 同名冲突时整体中止、不覆盖不部分移动；
- 按卷归档 dry-run 预览（修复 --dry-run --group-by-volume 的 BatchInfo.stat 崩溃）。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.cli.commands import batch as batch_module
from src.config.presets import get_preset
from src.core.exceptions import CLIError, ErrorCodes
from src.executors.batcher import BatcherExecutor
from src.executors.batcher_components import BatchDissolver, FileCollector


def _run(coro):
    return asyncio.run(coro)


def _make_executor(max_files_per_batch: int = 2) -> BatcherExecutor:
    cfg = get_preset("balanced")
    cfg.batch.max_files_per_batch = max_files_per_batch
    executor = BatcherExecutor(cfg)
    _run(executor.initialize())
    return executor


def _audio(path: Path, size: int = 10) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"a" * size)
    return path


# ---------------------------------------------------------------------------
# 读取曾 batch 过的目录
# ---------------------------------------------------------------------------


def test_collect_reads_previous_batch_directories(tmp_path: Path) -> None:
    _audio(tmp_path / "001.mp3")
    _audio(tmp_path / "batches" / "batch_002-002" / "002.mp3")
    _audio(tmp_path / "batches" / "batch_003-004" / "003.mp3")
    _audio(tmp_path / "batches" / "batch_003-004" / "004.mp3")
    # 非 batch_ 前缀目录不应当作批次读取
    _audio(tmp_path / "other" / "099.mp3")

    files = FileCollector().collect(tmp_path)

    assert [p.name for _num, p in files] == ["001.mp3", "002.mp3", "003.mp3", "004.mp3"]


def test_execute_rebatch_reads_previous_batches_and_adds_new_files(tmp_path: Path) -> None:
    src = tmp_path / "audio"
    for i in range(1, 6):
        _audio(src / f"{i:03d}.mp3")

    result = _run(_make_executor(2).execute(src, src / "batches"))
    assert result.is_success
    assert [b.name for b in result.data] == ["batch_1-2", "batch_3-4", "batch_5-5"]

    # 新增顶层文件后重新 batch：既有批次内文件也要被读到并重新分批
    _audio(src / "006.mp3")
    result2 = _run(_make_executor(2).execute(src, src / "batches"))
    assert result2.is_success
    assert [b.name for b in result2.data] == ["batch_1-2", "batch_3-4", "batch_5-6"]

    batches_dir = src / "batches"
    assert sorted(d.name for d in batches_dir.iterdir() if d.is_dir()) == ["batch_1-2", "batch_3-4", "batch_5-6"]
    assert list(src.glob("*.mp3")) == []
    names_by_dir = {d.name: sorted(f.name for f in d.iterdir()) for d in batches_dir.iterdir() if d.is_dir()}
    assert names_by_dir["batch_1-2"] == ["001.mp3", "002.mp3"]
    assert names_by_dir["batch_5-6"] == ["005.mp3", "006.mp3"]


def test_rebatch_with_new_batch_size_cleans_stale_dirs(tmp_path: Path) -> None:
    src = tmp_path / "audio"
    for i in range(1, 7):
        _audio(src / f"{i:03d}.mp3")

    _run(_make_executor(2).execute(src, src / "batches"))
    assert sorted(d.name for d in (src / "batches").iterdir() if d.is_dir()) == [
        "batch_1-2",
        "batch_3-4",
        "batch_5-6",
    ]

    result = _run(_make_executor(3).execute(src, src / "batches"))
    assert result.is_success
    assert [b.name for b in result.data] == ["batch_1-3", "batch_4-6"]
    assert sorted(d.name for d in (src / "batches").iterdir() if d.is_dir()) == ["batch_1-3", "batch_4-6"]
    for batch_dir in (src / "batches").iterdir():
        if batch_dir.is_dir():
            assert len(list(batch_dir.glob("*.mp3"))) == 3


def test_dry_run_on_batched_directory_lists_files(tmp_path: Path) -> None:
    src = tmp_path / "audio"
    for i in range(1, 4):
        _audio(src / f"{i:03d}.mp3")
    executor = _make_executor(2)
    _run(executor.execute(src, src / "batches"))

    result = _run(executor.dry_run(src))

    assert result.is_success
    assert sum(len(b.files) for b in result.data) == 3


def test_rebatch_rejects_duplicate_file_names_before_moving(tmp_path: Path) -> None:
    src = tmp_path / "audio"
    _audio(src / "001.mp3")
    _audio(src / "batches" / "batch_1-1" / "001.mp3")

    result = _run(_make_executor(2).execute(src, src / "batches"))

    assert not result.success
    assert result.error_code == ErrorCodes.BATCH_FAILED.value
    assert (src / "001.mp3").exists()
    assert (src / "batches" / "batch_1-1" / "001.mp3").exists()


# ---------------------------------------------------------------------------
# 解散批次
# ---------------------------------------------------------------------------


def test_dissolve_restores_files_to_source_and_removes_batches_dir(tmp_path: Path) -> None:
    src = tmp_path / "audio"
    for i in range(1, 5):
        _audio(src / f"{i:03d}.mp3", size=16)
    executor = _make_executor(2)
    _run(executor.execute(src, src / "batches"))
    assert (src / "batches").is_dir()

    result = _run(executor.dissolve(src))

    assert result.is_success
    assert sorted(p.name for p in result.data) == ["001.mp3", "002.mp3", "003.mp3", "004.mp3"]
    assert all(p.parent == src for p in result.data)
    assert sorted(p.name for p in src.glob("*.mp3")) == ["001.mp3", "002.mp3", "003.mp3", "004.mp3"]
    assert not (src / "batches").exists()
    assert result.metrics.bytes_processed == 64
    assert result.metrics.request_count == 2


def test_dissolve_dry_run_does_not_move_files(tmp_path: Path) -> None:
    src = tmp_path / "audio"
    _audio(src / "batches" / "batch_1-2" / "001.mp3", size=8)
    _audio(src / "batches" / "batch_1-2" / "002.mp3", size=8)

    plan = BatchDissolver().plan(src)
    assert [dest.name for _src, dest in plan] == ["001.mp3", "002.mp3"]

    result = _run(_make_executor().dissolve(src, dry_run=True))

    assert result.is_success
    assert [p.name for p in result.data] == ["001.mp3", "002.mp3"]
    assert (src / "batches" / "batch_1-2" / "001.mp3").exists()
    assert not (src / "001.mp3").exists()
    assert (src / "batches").is_dir()


def test_dissolve_conflict_aborts_without_touching_files(tmp_path: Path) -> None:
    src = tmp_path / "audio"
    _audio(src / "001.mp3", size=8)  # 源目录已有同名文件
    _audio(src / "batches" / "batch_1-1" / "001.mp3", size=99)
    _audio(src / "batches" / "batch_1-1" / "002.mp3", size=8)

    result = _run(_make_executor().dissolve(src))

    assert not result.success
    assert result.error_code == ErrorCodes.BATCH_FAILED.value
    assert "同名" in (result.error or "")
    # 不发生部分移动：批次内文件仍在、顶层文件未被覆盖
    assert (src / "001.mp3").stat().st_size == 8
    assert (src / "batches" / "batch_1-1" / "001.mp3").exists()
    assert (src / "batches" / "batch_1-1" / "002.mp3").exists()
    assert not (src / "002.mp3").exists()


def test_dissolve_duplicate_names_across_batches_detected(tmp_path: Path) -> None:
    _audio(tmp_path / "batches" / "batch_1-1" / "dup.mp3")
    _audio(tmp_path / "batches" / "batch_2-2" / "dup.mp3")

    result = _run(_make_executor().dissolve(tmp_path))

    assert not result.success
    assert result.error_code == ErrorCodes.BATCH_FAILED.value
    assert (tmp_path / "batches" / "batch_1-1" / "dup.mp3").exists()
    assert (tmp_path / "batches" / "batch_2-2" / "dup.mp3").exists()


def test_dissolve_without_batches_reports_no_files(tmp_path: Path) -> None:
    _audio(tmp_path / "001.mp3")

    result = _run(_make_executor().dissolve(tmp_path))

    assert not result.success
    assert result.error_code == ErrorCodes.NO_FILES.value


# ---------------------------------------------------------------------------
# 按卷归档 dry-run 预览
# ---------------------------------------------------------------------------


def test_dry_run_group_by_volume_lists_plans_without_writing(tmp_path: Path) -> None:
    src = tmp_path / "vols"
    for vol in ("vol01", "vol02"):
        for ch in (1, 2):
            _audio(src / vol / f"{ch:02d}.mp3", size=10)

    out = src / "archives"
    result = _run(_make_executor().dry_run_group_by_volume(src, out))

    assert result.is_success
    assert [p.archive_path.name for p in result.data] == ["vol01.zip", "vol02.zip"]
    assert all(p.total_size == 20 for p in result.data)
    assert not out.exists()


# ---------------------------------------------------------------------------
# CLI 接线
# ---------------------------------------------------------------------------


def _patch_cli(monkeypatch) -> None:
    monkeypatch.setattr(batch_module, "ConfigManager", lambda: MagicMock(get_config=lambda: get_preset("balanced")))
    monkeypatch.setattr(batch_module, "get_output", lambda: MagicMock())


def test_handle_batch_unbatch_restores_files(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "audio"
    _audio(src / "batches" / "batch_1-2" / "001.mp3")
    _audio(src / "batches" / "batch_1-2" / "002.mp3")
    _patch_cli(monkeypatch)

    batch_module.handle_batch(src, None, False, False, False, True)

    assert sorted(p.name for p in src.glob("*.mp3")) == ["001.mp3", "002.mp3"]
    assert not (src / "batches").exists()


def test_handle_batch_unbatch_dry_run_keeps_structure(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "audio"
    _audio(src / "batches" / "batch_1-1" / "001.mp3")
    _patch_cli(monkeypatch)

    batch_module.handle_batch(src, None, True, False, False, True)

    assert (src / "batches" / "batch_1-1" / "001.mp3").exists()
    assert not (src / "001.mp3").exists()


def test_handle_batch_reads_batched_directory_without_empty_error(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "audio"
    for i in range(1, 4):
        _audio(src / f"{i:03d}.mp3")
    _run(_make_executor(2).execute(src, src / "batches"))
    _patch_cli(monkeypatch)

    # 曾 batch 过的目录再次执行 dry-run：不应因顶层无音频而提前返回
    batch_module.handle_batch(src, 2, True, False, False, False)

    assert len(list((src / "batches").glob("*/*.mp3"))) == 3


def test_handle_batch_unbatch_rejects_group_by_volume(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(batch_module, "get_output", lambda: MagicMock())

    with pytest.raises(CLIError):
        batch_module.handle_batch(tmp_path, None, False, True, False, True)


def test_handle_batch_group_by_volume_dry_run_lists_volumes(tmp_path: Path, monkeypatch) -> None:
    """按卷目录的音频在卷子目录内：CLI 不得按顶层 glob 误报空输入（旧行为）。"""
    src = tmp_path / "vols"
    for vol in ("vol01", "vol02"):
        _audio(src / vol / "01.mp3")
    _patch_cli(monkeypatch)

    batch_module.handle_batch(src, None, True, True, False, False)

    assert not (src / "archives").exists()
    # 原文件保持不动（按卷归档只读原文件、生成 ZIP）
    assert (src / "vol01" / "01.mp3").exists()
    assert (src / "vol02" / "01.mp3").exists()
