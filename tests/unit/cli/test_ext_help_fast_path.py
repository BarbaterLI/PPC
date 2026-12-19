"""``ppc ext`` 帮助路径快速注册回归测试。

背景：``help-bench-report.md`` 中 ``ppc ext --help`` / 各扩展子命令 ``--help``
需 9–10 s（其它命令 0.5–0.9 s），原因是 ext 调用无视帮助场景，统一加载扩展
框架 + 配置管理器 + 扩展运行时（连带导入 edge_tts 等）。修复后：
* ``ext_cli_mode`` 对内置 ext 子命令返回 none、对帮助场景返回 lazy；
* 轻量路径直接扫描 manifest + cli.py，不导入 ``src.extensions`` /
  ``src.config`` / ``src.engines.edge_tts``；
* 帮助输出与完整加载路径逐字节一致（命令齐全）。
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from src.cli.app_registration import ext_cli_mode
from src.cli.lazy_extension_cli import collect_lazy_cli_specs


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--help"], "none"),
        (["split", "--help"], "none"),
        (["config", "get", "--key", "tts.voice"], "none"),
        (["ext"], "lazy"),
        (["ext", "--help"], "lazy"),
        (["--json", "ext", "--help"], "lazy"),
        (["ext", "list", "--help"], "none"),
        (["ext", "list"], "none"),
        (["ext", "install", "x.ppcext.zip"], "none"),
        (["ext", "fanqie", "--help"], "lazy"),
        (["ext", "fanqie", "install", "--help"], "lazy"),
        (["ext", "balcon", "status"], "full"),
        (["ext", "blb2txt", "formats"], "full"),
    ],
)
def test_ext_cli_mode_routes_help_and_builtin_fast(args: list[str], expected: str) -> None:
    assert ext_cli_mode(args) == expected


def test_collect_lazy_cli_specs_finds_builtin_extensions() -> None:
    specs = collect_lazy_cli_specs()
    by_name = {spec["name"]: spec for spec in specs}
    assert {"balcon", "blb2txt", "fanqie"} <= set(by_name)
    assert by_name["fanqie"]["description"]
    assert by_name["fanqie"]["cli_path"].name == "cli.py"
    # 按名称排序，保证帮助列表顺序稳定
    assert [spec["name"] for spec in specs] == sorted(by_name)


def test_ext_help_subprocess_is_light_and_complete() -> None:
    """真实 CLI 进程：帮助命令完整、且不导入重模块。"""
    proc = subprocess.run(
        [sys.executable, "-X", "importtime", "ppc.py", "ext", "fanqie", "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    # 子命令帮助完整（与原实现一致）
    for text in ("install", "update", "tui", "server", "uninstall", "config"):
        assert text in proc.stdout
    imported = [
        line.split("|")[-1].strip()
        for line in proc.stderr.splitlines()
        if line.startswith("import time:")
    ]
    assert imported, "importtime 未输出模块列表"
    for heavy in ("src.extensions", "src.config", "src.engines.edge_tts", "src.engines.http_client"):
        assert not any(mod == heavy or mod.startswith(heavy + ".") for mod in imported), heavy
