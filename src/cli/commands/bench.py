"""性能基线命令 - ``ppc bench``：冷启动 / 音频合并 / IO 单遍 三元组。

设计原则：
- 完全离线可跑（merge 需要 ffmpeg 生成测试段；缺失时该子项自动跳过并说明）；
- 结果是一份可 JSON 序列化的 dict，便于 ``--save`` 落盘做前后对照；
- 只测不判：阈值回归判断放在 CI / 人工对比层。
"""

from __future__ import annotations

import gc
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ...core.exceptions import CLIError
from ...core.exceptions import ErrorCodes as E
from ..output import console

_WARMUP_RUNS = 1
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# startup
# ---------------------------------------------------------------------------


def bench_startup(iterations: int = 5) -> dict[str, Any]:
    """测量 ``ppc --version`` 热启动墙钟 + import 预算（-X importtime 解析）。

    另测真实命令（``--help`` / 子命令帮助）启动墙钟：``--version`` 走
    ppc.py 的快速逃生路径（不导入 Typer/输出栈），不能代表真实命令首屏延迟。
    """
    from src.utils.paths import get_process_executable, is_nuitka

    compiled = is_nuitka()
    if compiled:
        # Nuitka 编译版：sys.executable 是虚构的 <dist>/python.exe（磁盘不存在），
        # 真实可执行文件由 __compiled__.process_exe 提供；磁盘上也没有 ppc.py。
        exe_path = get_process_executable()
        bin_dir = str(exe_path.parent)
        base_cmd = [str(exe_path)]
        run_cwd: str | None = bin_dir
    else:
        run_cwd = str(_PROJECT_ROOT)
        base_cmd = [sys.executable, "ppc.py"]

    cmds = [*base_cmd, "--version"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")

    for _ in range(_WARMUP_RUNS):  # 排除冷页缓存噪声
        subprocess.run(cmds, cwd=run_cwd, env=env, capture_output=True, check=False)

    times_ms: list[float] = []
    for _ in range(max(1, iterations)):
        t0 = time.perf_counter()
        subprocess.run(cmds, cwd=run_cwd, env=env, capture_output=True, check=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 真实命令启动（导入 Typer/输出/子命令等完整链）
    real_commands = {
        "help": [*base_cmd, "--help"],
        "split_help": [*base_cmd, "split", "--help"],
        "config_get": [*base_cmd, "config", "get", "--key", "tts.voice"],
    }
    real_results: dict[str, Any] = {}
    for label, cmd in real_commands.items():
        subprocess.run(cmd, cwd=run_cwd, env=env, capture_output=True, check=False)
        samples: list[float] = []
        for _ in range(max(1, iterations)):
            t0 = time.perf_counter()
            subprocess.run(cmd, cwd=run_cwd, env=env, capture_output=True, check=False)
            samples.append((time.perf_counter() - t0) * 1000.0)
        sorted_samples = sorted(samples)
        real_results[label] = {
            "wall_ms_p50": round(sorted_samples[len(sorted_samples) // 2], 1),
            "wall_ms_min": round(sorted_samples[0], 1),
            "wall_ms_max": round(sorted_samples[-1], 1),
        }

    total_self_ms = 0.0
    module_count = 0
    self_by_mod: list[tuple[int, str]] = []
    if not compiled:
        # 编译版不解析 Python -X importtime（二进制走 Typer 会拒绝 -X 参数）
        proc = subprocess.run(
            [sys.executable, "-X", "importtime", "ppc.py", "--version"],
            cwd=run_cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        for line in (proc.stderr or "").splitlines():
            if not line.startswith("import time:"):
                continue
            try:
                self_us, _cum, name = line.removeprefix("import time:").split("|")
                s = int(self_us.strip())
            except ValueError:
                continue  # 表头行 "self [us] | ..."
            module_count += 1
            total_self_ms += s / 1000.0
            self_by_mod.append((s, name.strip()))
    top = sorted(self_by_mod, reverse=True)[:8]

    ts = sorted(times_ms)
    return {
        "wall_ms_p50": round(ts[len(ts) // 2], 1),
        "wall_ms_min": round(ts[0], 1),
        "wall_ms_max": round(ts[-1], 1),
        "modules_imported": module_count,
        "import_self_ms": round(total_self_ms, 1),
        "top_self_imports_us": [{"module": n, "self_us": s} for s, n in top],
        "real_commands": real_results,
    }


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------


def _which(tool: str) -> str | None:
    return shutil.which(tool)


def _gen_mp3_segments(out_dir: Path, n: int, each_seconds: float = 1.0) -> list[Path]:
    """用 ffmpeg 生成 n 个 24kHz mono 48k MP3 测试段（与 Edge TTS 参数一致）。"""
    ffmpeg = _which("ffmpeg")
    if ffmpeg is None:
        raise CLIError(E.E_BUSINESS, "merge 基准需要 ffmpeg 生成测试段（未找到）", hint="安装 ffmpeg 或跳过 merge 基准")
    segs: list[Path] = []
    for i in range(n):
        p = out_dir / f"seg_{i:03d}.mp3"
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=24000:cl=mono",
                "-t",
                str(each_seconds),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "48k",
                str(p),
            ],
            check=True,
            capture_output=True,
        )
        segs.append(p)
    return segs


def _probe_duration(path: Path) -> float | None:
    ffprobe = _which("ffprobe")
    if ffprobe is None:
        return None
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def _rss_mb() -> float:
    import psutil

    gc.collect()
    return psutil.Process().memory_info().rss / 1e6


def bench_merge(segments: int = 60, silence_ms: int = 100) -> dict[str, Any]:
    """测量当前 AudioMerger 合并 N 段的耗时/内存放大/时长正确性。

    并对比同构 MP3 零解码快路径（src.audio.mp3_concat）的耗时。
    """
    result: dict[str, Any] = {}
    workdir = Path(tempfile.mkdtemp(prefix="ppc_bench_merge_"))
    try:
        try:
            segs = _gen_mp3_segments(workdir, segments)
        except FileNotFoundError as e:  # pragma: no cover - ffmpeg 中途消失
            return {"skipped": f"ffmpeg 生成测试段失败: {e}"}
        except CLIError as e:
            return {"skipped": str(e)}

        from ...executors.merger import AudioMerger

        merger = AudioMerger(silence_ms=silence_ms)
        out_py = workdir / "merged_pydub.mp3"

        rss0 = _rss_mb()
        t0 = time.perf_counter()
        # 强制 pydub 慢路（merge() 现默认优先零解码拼接）
        mr = merger._merge_multi(segs, out_py, silence_ms, False, None)
        wall = time.perf_counter() - t0
        rss1 = _rss_mb()

        # 期望时长按实测段长计算：ffmpeg 编码的 1s 段实际 ~1.056s（LAME padding），
        # 直接按 segments*1.0 估算会得出 ~5% 的假"时长偏差"（65.9 vs 70.69）。
        actual_seg_s = _probe_duration(segs[0]) if segs else None
        expected = (
            segments * (actual_seg_s if actual_seg_s is not None else 1.0)
            + (segments - 1) * silence_ms / 1000.0
        )
        result["segment_duration_probe_s"] = round(actual_seg_s, 3) if actual_seg_s is not None else None
        result["pydub"] = {
            "success": mr.success,
            "wall_ms": round(wall * 1000, 1),
            "rss_delta_mb": round(max(0.0, rss1 - rss0), 1),
            "out_bytes": out_py.stat().st_size if out_py.exists() else 0,
            "duration_probe_s": _probe_duration(out_py),
            "duration_expected_s": round(expected, 2),
        }
        if not mr.success:
            result["pydub"]["error"] = mr.error

        # 快路径：同构 MP3 零解码拼接（src/audio/mp3_concat.py）
        try:
            from ...audio.mp3_concat import concat_mp3_files  # type: ignore[import-not-found]

            out_fast = workdir / "merged_fast.mp3"
            t0 = time.perf_counter()
            fr = concat_mp3_files(segs, out_fast, silence_ms=silence_ms)
            wall_f = time.perf_counter() - t0
            result["fast_join"] = {
                "success": bool(getattr(fr, "success", True)),
                "wall_ms": round(wall_f * 1000, 1),
                "speedup_vs_pydub": round(wall / wall_f, 1) if wall_f > 0 else None,
                "duration_probe_s": _probe_duration(out_fast),
                "duration_expected_s": round(expected, 2),
            }
        except ImportError as e:
            result["fast_join"] = {"error": f"fast_join 不可用（导入失败: {e}）"}
        return result
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# io (pipeline pass counting)
# ---------------------------------------------------------------------------


class _Counter:
    def __init__(self) -> None:
        self.count = 0

    def reset(self) -> None:
        self.count = 0


def bench_io(files: int = 12, chars_per_file: int = 8000) -> dict[str, Any]:
    """离线跑一遍批量注册+执行，统计每文件的重复读取/探测/分段遍数。

    引擎合成用桩替换（写占位 mp3），计数 pathlib 读取、编码探测、
    TextSegmenter.split 与目录扫描调用次数。读取/扫描只统计语料目录内
    的调用，排除 importlib.metadata 等无关 IO。
    """
    import asyncio as _asyncio

    counters = {
        "read_text": _Counter(),
        "detect_encoding": _Counter(),
        "quick_probe": _Counter(),
        "split": _Counter(),
        "dir_scan": _Counter(),
    }

    workdir = Path(tempfile.mkdtemp(prefix="ppc_bench_io_"))
    in_dir = workdir / "in"
    out_dir = workdir / "out"
    in_dir.mkdir(parents=True)
    for i in range(files):
        body = "这是一段基准测试文本，用来触发分段。" * (chars_per_file // 19)
        (in_dir / f"chapter_{i:03d}.txt").write_text(body, encoding="utf-8")

    orig_read_text = pathlib.Path.read_text
    orig_glob = pathlib.Path.glob
    orig_rglob = pathlib.Path.rglob
    corpus = str(in_dir)

    def read_text_counter(self: Path, *a: Any, **kw: Any) -> Any:
        if str(self).startswith(corpus):
            counters["read_text"].count += 1
        return orig_read_text(self, *a, **kw)

    def scan_counter(fn: Any):
        def wrapper(self: Path, pattern: str, *a: Any, **kw: Any) -> Any:
            if str(self).startswith(corpus) and ("txt" in pattern):
                counters["dir_scan"].count += 1
            return fn(self, pattern, *a, **kw)

        return wrapper

    pathlib.Path.read_text = read_text_counter  # type: ignore[method-assign]
    pathlib.Path.glob = scan_counter(orig_glob)  # type: ignore[method-assign]
    pathlib.Path.rglob = scan_counter(orig_rglob)  # type: ignore[method-assign]

    import src.executors.tts_executor as tts_executor_mod
    import src.text.segmenter as segmenter_mod
    import src.utils.files as files_mod

    orig_detect = files_mod.detect_encoding
    orig_probe = files_mod.quick_probe
    orig_split = segmenter_mod.TextSegmenter.split
    try:
        from ...config.schemas import PPCConfig
        from ...engines.tts_engine import TTSEngine
        from ...executors import TTSExecutor
        from ...reliability import ExecutionResult

        def detect_counter(p: Path, *a: Any, **kw: Any) -> Any:
            if Path(p).suffix.lower() == ".txt":
                counters["detect_encoding"].count += 1
            return orig_detect(p, *a, **kw)

        def probe_counter(p: Path, *a: Any, **kw: Any) -> Any:
            if str(p).startswith(corpus):
                counters["quick_probe"].count += 1
            return orig_probe(p, *a, **kw)

        def split_counter(self: Any, text: str, max_len: int) -> Any:
            counters["split"].count += 1
            return orig_split(self, text, max_len)

        async def stub_synth(self: Any, text: str, output_path: Path, **kw: Any) -> ExecutionResult:
            # 仅替换网络合成；保留真实分段/规范化路径，否则 split 计数恒为 0
            # （基准盲区：看起来"分段零开销"，实际长文本仍会走 segmenter）。
            max_len = getattr(getattr(self, "tts_config", None), "max_segment_length", 0) or 0
            if max_len and len(text) > max_len:
                self._text_segmenter.split(text, max_len)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00")  # 占位音频
            return ExecutionResult.ok(output_path)

        files_mod.detect_encoding = detect_counter
        files_mod.quick_probe = probe_counter  # read_text_auto 经模块全局解析，一并计数
        segmenter_mod.TextSegmenter.split = split_counter  # type: ignore[method-assign]
        TTSEngine.synthesize_segmented = stub_synth  # type: ignore[assignment]

        cfg = PPCConfig()
        cfg.tts.concurrency = 4
        cfg.tts.ramp_up_enabled = False

        async def _run() -> Any:
            async with TTSExecutor(cfg) as ex:
                await ex.initialize()
                return await ex.add_batch(in_dir, out_dir, recursive=False)

        t0 = time.perf_counter()
        try:
            batch = _asyncio.run(_run())
        finally:
            wall = time.perf_counter() - t0
    except Exception as exc:  # pragma: no cover - bench 诊断路径
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        pathlib.Path.read_text = orig_read_text  # type: ignore[method-assign]
        pathlib.Path.glob = orig_glob  # type: ignore[method-assign]
        pathlib.Path.rglob = orig_rglob  # type: ignore[method-assign]
        tts_executor_mod.detect_encoding = orig_detect  # type: ignore[attr-defined]
        files_mod.detect_encoding = orig_detect
        files_mod.quick_probe = orig_probe
        segmenter_mod.TextSegmenter.split = orig_split  # type: ignore[method-assign]
        shutil.rmtree(workdir, ignore_errors=True)

    return {
        "files": files,
        "wall_ms": round(wall * 1000, 1),
        "batch_total": getattr(batch, "total", None),
        "batch_succeeded": getattr(batch, "succeeded", None),
        "per_file": {
            "read_text_calls": round(counters["read_text"].count / files, 2),
            "detect_encoding_calls": round(counters["detect_encoding"].count / files, 2),
            "quick_probe_calls": round(counters["quick_probe"].count / files, 2),
            "segmenter_split_calls": round(counters["split"].count / files, 2),
            "dir_scan_calls": round(counters["dir_scan"].count / files, 2),
        },
    }


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

_CHECKS = {"startup", "merge", "io"}


def handle_bench(
    which: str,
    *,
    iterations: int = 5,
    segments: int = 60,
    files: int = 12,
    save: Path | None = None,
    json_output: bool = False,
) -> dict[str, Any]:
    """执行选定的基准并输出报告。返回完整结果 dict（便于测试）。"""
    which = (which or "all").lower()
    if which == "all":
        selected = ["startup", "merge", "io"]
    elif which in _CHECKS:
        selected = [which]
    else:
        raise CLIError(E.E_BUSINESS, f"未知基准 '{which}'，可选: all|startup|merge|io")

    # P2-14: ``--json`` 模式下 stdout 必须是纯 JSON。进度/落盘提示属于人类
    # 可读信息，旧实现混入 stdout 会让 ``json.loads(ppc_output)`` 直接失败；
    # 这里统一改走 stderr（非 JSON 模式仍由 Rich 输出到 stdout）。
    def _human(message: str, plain: str | None = None) -> None:
        if json_output:
            print(plain if plain is not None else message, file=sys.stderr)
        else:
            console.print(message)

    results: dict[str, Any] = {"version_meta": {"ts": time.time()}}
    for name in selected:
        _human(f"[dim]▶ bench {name} ...[/dim]", f"▶ bench {name} ...")
        if name == "startup":
            results["startup"] = bench_startup(iterations)
        elif name == "merge":
            results["merge"] = bench_merge(segments)
        else:
            results["io"] = bench_io(files)

    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        _human(f"[dim]基线已保存: {save}[/dim]", f"基线已保存: {save}")

    if json_output:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        _render_report(results)
    return results


def _render_report(results: dict[str, Any]) -> None:
    from ..output import console as _c

    st = results.get("startup")
    if st:
        _c.print(
            f"  [bold]startup[/bold]: p50={st['wall_ms_p50']}ms "
            f"(min={st['wall_ms_min']} max={st['wall_ms_max']}) "
            f"imports={st['modules_imported']} import_self={st['import_self_ms']}ms"
        )
        for label, r in (st.get("real_commands") or {}).items():
            _c.print(
                f"    real {label}: p50={r.get('wall_ms_p50')}ms "
                f"(min={r.get('wall_ms_min')} max={r.get('wall_ms_max')})"
            )
    mg = results.get("merge")
    if mg:
        if mg.get("skipped"):
            _c.print(f"  [bold]merge[/bold]: skipped - {mg['skipped']}")
        else:
            _c.print("  [bold]merge[/bold]:")
            for route in ("pydub", "fast_join"):
                r = mg.get(route)
                if not r:
                    continue
                if r.get("error"):
                    _c.print(f"    {route}: {r['error']}")
                    continue
                _c.print(
                    f"    {route}: wall={r.get('wall_ms')}ms rss={r.get('rss_delta_mb')}MB "
                    f"dur={r.get('duration_probe_s')}/{r.get('duration_expected_s')}s"
                    + (f" speedup={r.get('speedup_vs_pydub')}x" if r.get("speedup_vs_pydub") else "")
                )
    io = results.get("io")
    if io and "per_file" in io:
        pf = io["per_file"]
        _c.print(
            f"  [bold]io[/bold]: {io['files']} files wall={io['wall_ms']}ms; "
            f"per-file read_text={pf['read_text_calls']} detect={pf['detect_encoding_calls']} "
            f"split={pf['segmenter_split_calls']} scan={pf['dir_scan_calls']}"
        )
