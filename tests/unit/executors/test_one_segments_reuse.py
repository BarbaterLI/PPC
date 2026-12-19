"""--one 预分段结果透传回归测试（避免章节文本二次 sanitize+split）。"""

from __future__ import annotations

import asyncio
from pathlib import Path

from src.cli.commands.convert import _count_segments
from src.config.schemas import PPCConfig
from src.engines.tts_engine import TTSEngine
from src.executors.tts_executor import TTSExecutor
from src.reliability import ExecutionResult


def test_count_segments_returns_segments_for_long_text(tmp_path: Path):
    cfg = PPCConfig()
    cfg.tts.max_segment_length = 100
    f = tmp_path / "long.txt"
    text = ("第一段内容。" * 30 + "\n") * 5
    f.write_text(text, encoding="utf-8")

    count, prefetched, segments = _count_segments(f, cfg.tts)
    assert prefetched == text
    assert segments is not None
    assert count == len(segments) > 1
    assert "".join(segments).replace("\n", "") == text.replace("\n", "")


def test_count_segments_short_text_skips_presegmentation(tmp_path: Path):
    cfg = PPCConfig()
    f = tmp_path / "short.txt"
    f.write_text("短文本。", encoding="utf-8")
    count, prefetched, segments = _count_segments(f, cfg.tts)
    assert (count, prefetched, segments) == (1, "短文本。", None)


def test_execute_forwards_segments_to_engine(tmp_path: Path):
    received: dict = {}

    class _StubEngine:
        async def synthesize_segmented(self, text, output_path, **kw):
            received["text"] = text
            received["segments"] = kw.get("segments")
            output_path.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00")
            return ExecutionResult.ok(output_path)

        async def cleanup(self) -> None:
            pass

    src = tmp_path / "a.txt"
    src.write_text("一段文本" * 100, encoding="utf-8")
    out = tmp_path / "a.mp3"
    segments = ["一段文本" * 50, "一段文本" * 50]

    async def _run():
        ex = TTSExecutor(PPCConfig())
        ex._initialized = True
        ex._engine = _StubEngine()
        return await ex.execute(src, out, text=src.read_text(encoding="utf-8"), segments=segments)

    result = asyncio.run(_run())
    assert result.success is True
    assert received["segments"] == segments


def test_engine_uses_supplied_segments_without_resplitting(tmp_path: Path, monkeypatch):
    cfg = PPCConfig()
    cfg.tts.max_segment_length = 50
    engine = TTSEngine(cfg)

    def _boom(*args, **kwargs):
        raise AssertionError("已提供 segments 时不应再次调用分段器")

    monkeypatch.setattr(engine._text_segmenter, "split", _boom)
    captured: dict = {}

    async def _fake_merge(segments, output_path, start_time, **kwargs):
        captured["segments"] = segments
        return ExecutionResult.ok(output_path)

    monkeypatch.setattr(engine, "_merge_segments_gated", _fake_merge)

    long_text = "这是一段足够长的文本。" * 20
    segments = ["这是第一段", "这是第二段"]
    out = tmp_path / "out.mp3"

    async def _run():
        try:
            return await engine.synthesize_segmented(long_text, out, segments=segments)
        finally:
            await engine.cleanup()

    result = asyncio.run(_run())
    assert result.success is True
    assert captured["segments"] == segments
