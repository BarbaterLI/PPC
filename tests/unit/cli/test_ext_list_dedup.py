"""``ppc ext list`` 扩展列表去重回归测试。

背景：内置扩展同时存在于 ``extensions/`` 目录（被 ``ExtensionPackageManager``
当作"扩展包"扫描到）与 loader 的已加载集合中。旧实现两处都无条件 append，
导致 ``ppc ext list`` 把 3 个内置扩展显示成 6 行，且前半数行 Description 为空
（目录扫描读不到 manifest 的 description）。本测试锁住去重与字段补齐行为。
"""

from __future__ import annotations

from src.cli.commands import ext as ext_cmd


def _fake_packages(*names: str) -> list[dict]:
    return [
        {"name": n, "version": "1.0.0", "type": "tool_integration", "description": None, "enabled": True}
        for n in names
    ]


class _FakeMeta:
    def __init__(self, name: str, description: str, version: str = "1.0.0") -> None:
        self.name = name
        self.description = description
        self.version = version
        self.extension_type = None


class _FakeExt:
    def __init__(self, name: str, description: str, version: str = "1.0.0") -> None:
        self.metadata = _FakeMeta(name, description, version)


class _FakeLoader:
    def __init__(self, exts: list[_FakeExt]) -> None:
        self._exts = exts

    def get_loaded_extensions(self) -> dict[str, _FakeExt]:
        return {e.metadata.name: e for e in self._exts}


def test_same_extension_is_not_listed_twice(monkeypatch):
    """目录扫描与 loader 命中的同名扩展只应出现一次（旧实现会重复）。"""
    import src.extensions.package as package_mod

    monkeypatch.setattr(
        package_mod.ExtensionPackageManager,
        "list_packages",
        lambda self: _fake_packages("balcon", "fanqie"),
    )
    monkeypatch.setattr(
        "src.cli.typer_app.get_extension_loader",
        lambda: _FakeLoader([_FakeExt("balcon", "后端"), _FakeExt("fanqie", "下载器")]),
    )

    records = ext_cmd.collect_extension_records()
    names = [r["name"] for r in records]

    assert names == ["balcon", "fanqie"], f"扩展被重复列出: {names}"
    assert len(names) == len(set(names))


def test_duplicate_entry_fills_missing_description(monkeypatch):
    """目录扫描拿不到 description 时，应由 loader 的元数据补齐。"""
    import src.extensions.package as package_mod

    monkeypatch.setattr(
        package_mod.ExtensionPackageManager,
        "list_packages",
        lambda self: _fake_packages("fanqie"),
    )
    monkeypatch.setattr(
        "src.cli.typer_app.get_extension_loader",
        lambda: _FakeLoader([_FakeExt("fanqie", "番茄小说下载器")]),
    )

    records = ext_cmd.collect_extension_records()

    assert len(records) == 1
    assert records[0]["description"] == "番茄小说下载器"


def test_loader_only_extension_is_kept(monkeypatch):
    """只由 loader 加载、不在扩展目录里的扩展仍应出现在列表中。"""
    import src.extensions.package as package_mod

    monkeypatch.setattr(package_mod.ExtensionPackageManager, "list_packages", lambda self: [])
    monkeypatch.setattr(
        "src.cli.typer_app.get_extension_loader",
        lambda: _FakeLoader([_FakeExt("builtin_only", "仅内置")]),
    )

    records = ext_cmd.collect_extension_records()

    assert [r["name"] for r in records] == ["builtin_only"]
    assert records[0]["source"] == "builtin"


def test_loader_failure_does_not_break_listing(monkeypatch):
    """loader 抛异常时退化为仅列扩展包，不能让整个命令崩掉。"""
    import src.extensions.package as package_mod

    monkeypatch.setattr(
        package_mod.ExtensionPackageManager,
        "list_packages",
        lambda self: _fake_packages("fanqie"),
    )

    def boom():
        raise RuntimeError("loader unavailable")

    monkeypatch.setattr("src.cli.typer_app.get_extension_loader", boom)

    records = ext_cmd.collect_extension_records()

    assert [r["name"] for r in records] == ["fanqie"]
