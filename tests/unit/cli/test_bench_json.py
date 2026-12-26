"""``ppc bench --json`` 的 stdout 必须是纯 JSON（P2-14）。

旧实现用全局 ``console.print`` 输出 "▶ bench …" 与 "基线已保存"，
会混进 stdout，导致 ``json.loads(output)`` 失败。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_bench_json_stdout_is_pure_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import src.cli.commands.bench as bench

    monkeypatch.setattr(
        bench,
        "bench_startup",
        lambda iterations: {"wall_ms_p50": 1.0, "wall_ms_min": 1.0, "wall_ms_max": 1.0,
                            "modules_imported": 1, "import_self_ms": 1.0},
    )

    save_path = tmp_path / "baseline.json"
    bench.handle_bench("startup", json_output=True, save=save_path)

    captured = capsys.readouterr()
    # stdout 必须可被 json.loads 直接解析（无人类可读前缀/后缀）
    payload = json.loads(captured.out)
    assert payload["startup"]["wall_ms_p50"] == 1.0
    # 人类可读进度与落盘提示改走 stderr
    assert "bench startup" in captured.err
    assert "基线已保存" in captured.err
    assert "bench startup" not in captured.out
    assert save_path.exists()


def test_bench_startup_nuitka_uses_binary_without_ppc_py(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nuitka 编译版 ``sys.executable`` 是 ppc 二进制本身，不能再拼 ppc.py 参数。"""
    import subprocess

    import src.cli.commands.bench as bench
    import src.utils.paths as paths

    exe = tmp_path / "ppc.exe"
    exe.write_bytes(b"MZ")
    monkeypatch.setattr(paths, "is_nuitka", lambda: True)
    # Nuitka standalone 的 sys.executable 指向不存在的 <dist>/python.exe，
    # 真实进程路径必须通过 get_process_executable() 获取。
    fake_python_exe = tmp_path / "python.exe"
    monkeypatch.setattr(bench.sys, "executable", str(fake_python_exe))
    monkeypatch.setattr(paths, "get_process_executable", lambda: exe)

    calls: list[tuple[list[str], str | None]] = []

    class _FakeProc:
        stderr = ""

    def _fake_run(cmd, **kwargs):
        calls.append((list(cmd), kwargs.get("cwd")))
        return _FakeProc()

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(bench, "_WARMUP_RUNS", 0)

    result = bench.bench_startup(iterations=1)

    assert calls, "应执行子进程基准"
    for cmd, cwd in calls:
        assert cmd[0] == str(exe)
        assert "ppc.py" not in cmd
        assert "-X" not in cmd, "Nuitka 二进制不接受解释器 -X importtime 参数"
        assert cwd == str(tmp_path)
    assert result["modules_imported"] == 0
    assert set(result["real_commands"]) == {"help", "split_help", "config_get"}


def test_bench_startup_source_keeps_ppc_py(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    import src.cli.commands.bench as bench
    import src.utils.paths as paths

    monkeypatch.setattr(paths, "is_nuitka", lambda: False)
    monkeypatch.setattr(bench, "_WARMUP_RUNS", 0)
    cmds_seen: list[list[str]] = []

    class _FakeProc:
        stderr = "import time: 1200 | 1500 | src.foo\n"

    def _fake_run(cmd, **kwargs):
        cmds_seen.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(subprocess, "run", _fake_run)
    result = bench.bench_startup(iterations=1)

    assert result["modules_imported"] == 1
    assert result["import_self_ms"] == 1.2
    assert all("ppc.py" in cmd for cmd in cmds_seen)
