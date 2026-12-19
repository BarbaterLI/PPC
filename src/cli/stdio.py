"""标准流 UTF-8 保障（轻量，不导入 rich）。

单独成模块的原因：``ppc --help`` 等帮助路径不需要加载完整的输出栈
（Rich / 渲染器 / 混入类），但仍需保证 Windows 传统控制台或重定向管道
的编码不是 UTF-8 时中文帮助不会抛 ``UnicodeEncodeError``。
"""

from __future__ import annotations

import io
import os
import sys


def ensure_utf8_streams() -> None:
    """把非 UTF-8 的 stdout/stderr 包装为 UTF-8（幂等、仅必要时执行）。"""
    if sys.stdout.encoding == "utf-8" and sys.stderr.encoding == "utf-8":
        return
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    stdout_buffer = getattr(sys.stdout, "buffer", None)
    stderr_buffer = getattr(sys.stderr, "buffer", None)
    if sys.stdout.encoding != "utf-8" and stdout_buffer is not None:
        sys.stdout = io.TextIOWrapper(stdout_buffer, encoding="utf-8", line_buffering=True)
    if sys.stderr.encoding != "utf-8" and stderr_buffer is not None:
        sys.stderr = io.TextIOWrapper(stderr_buffer, encoding="utf-8", line_buffering=True)
