"""版本号单一来源守护测试。

约定：当前应用版本号字符串只允许出现在 ``src/version.py``（及用户数据
``config.yml``、测试夹具）中；``src/`` 其余源码与配置模板必须引用
``src.version.__version__`` 或使用 ``{{version}}`` 占位符，避免升版时漂移。
"""

from __future__ import annotations

from pathlib import Path

from src.version import __version__

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"


def _iter_source_files():
    for path in sorted(SRC_ROOT.rglob("*.py")):
        yield path
    yield SRC_ROOT / "config" / "templates" / "config_template.yml"


def test_current_version_literal_only_in_version_py():
    offenders: list[str] = []
    for path in _iter_source_files():
        text = path.read_text(encoding="utf-8")
        if __version__ in text and path.name != "version.py":
            offenders.append(path.relative_to(SRC_ROOT.parent).as_posix())
    assert not offenders, f"版本号 {__version__} 字面量散落在: {offenders}（应引用 src.version）"


def test_version_is_valid_semver():
    """``x.y.z`` 或 ``x.y.z-<prerelease>``（tag 风格，如 12.0.1-rc2-pre.1）。"""
    import re

    core = __version__.split("-", 1)[0]
    assert re.fullmatch(r"\d+\.\d+\.\d+", core), f"版本号应为 x.y.z[-prerelease]: {__version__}"
    if "-" in __version__:
        suffix = __version__.split("-", 1)[1]
        assert re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z.\-]*", suffix), f"预发布后缀非法: {__version__}"


def test_dist_version_falls_back_to_metadata_when_no_dist_info_dir(
    monkeypatch, tmp_path
) -> None:
    """Nuitka 二进制中 purelib 下没有 ``*.dist-info`` 目录，回退 importlib.metadata。"""
    from importlib.metadata import version as real_version

    from src.cli.version_info import _dist_version_from_site

    monkeypatch.setattr("sysconfig.get_path", lambda _key: str(tmp_path))
    # 空目录下扫描不到 dist-info，应回退 metadata 查到环境中真实安装的 rich 版本
    assert _dist_version_from_site("rich") == real_version("rich")


def test_pyproject_version_matches():
    import tomllib

    pyproject = SRC_ROOT.parent / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["version"] == __version__
