"""扩展按类型按需加载回归测试。

背景：``load_active_extensions`` 每次进程首次取用任意类型扩展都会
``load_all_extensions()`` 全量加载（实测 2.4–3.0 s，含 fanqie 等无关扩展），
再按类型过滤。本文件锁住按需加载契约：
* manifest 已声明类型的扩展只在请求类型命中时才加载；
* 未知类型（单文件/无 manifest）保持原行为（放行由加载期判定）；
* 依赖闭包内的扩展随被依赖者一并加载；
* 同类型重复请求不重复加载，后续请求其它类型时增量加载。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import yaml

from src.extensions.base.enums import ExtensionType
from src.extensions.loader import ExtensionLoader


def _make_package(
    tmp_path: Path,
    name: str,
    *,
    extension_type: str | None = "tool_integration",
    dependencies: list[str] | None = None,
) -> Path:
    pkg_dir = tmp_path / name
    pkg_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "name": name,
        "version": "1.0.0",
        "package_type": "python",
        "entry_point": "extension:Ext",
        "dependencies": dependencies or [],
    }
    if extension_type is not None:
        manifest["extension_type"] = extension_type
        (pkg_dir / "manifest.yml").write_text(yaml.dump(manifest, allow_unicode=True), encoding="utf-8")
    # extension_type=None 时不写 manifest：模拟「无 manifest、类型未知」的包
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    return pkg_dir


def _ext_info(path: Path, kind: str = "package") -> dict:
    return {"type": kind, "path": path}


def _names(infos: list[dict]) -> list[str]:
    return [info["path"].name if info["type"] == "package" else info["path"].stem for info in infos]


def test_filter_keeps_only_requested_type_and_unknown(tmp_path):
    loader = ExtensionLoader(extension_dirs=[tmp_path])
    split_pkg = _make_package(tmp_path, "a_split", extension_type="split_strategy")
    backend_pkg = _make_package(tmp_path, "b_backend", extension_type="tts_backend")
    pre_pkg = _make_package(tmp_path, "c_pre", extension_type="text_preprocessor")
    unknown_pkg = _make_package(tmp_path, "d_unknown", extension_type=None)
    file_ext = tmp_path / "single.py"
    file_ext.write_text("", encoding="utf-8")

    infos = [
        _ext_info(split_pkg),
        _ext_info(backend_pkg),
        _ext_info(pre_pkg),
        _ext_info(unknown_pkg),
        _ext_info(file_ext, "file"),
    ]
    filtered = loader._filter_extensions_by_types(infos, {ExtensionType.SPLIT_STRATEGY})

    assert _names(filtered) == ["a_split", "d_unknown", "single"]


def test_filter_includes_transitive_dependencies(tmp_path):
    loader = ExtensionLoader(extension_dirs=[tmp_path])
    helper = _make_package(tmp_path, "helper", extension_type="tool_integration")
    consumer = _make_package(
        tmp_path, "consumer", extension_type="split_strategy", dependencies=["helper"]
    )
    unrelated = _make_package(tmp_path, "unrelated", extension_type="tts_backend")

    infos = [_ext_info(helper), _ext_info(consumer), _ext_info(unrelated)]
    filtered = loader._filter_extensions_by_types(infos, {ExtensionType.SPLIT_STRATEGY})

    assert _names(filtered) == ["helper", "consumer"]


def test_filter_empty_input_and_no_match(tmp_path):
    loader = ExtensionLoader(extension_dirs=[tmp_path])
    pkg = _make_package(tmp_path, "backend", extension_type="tts_backend")
    assert loader._filter_extensions_by_types([], {ExtensionType.SPLIT_STRATEGY}) == []
    assert loader._filter_extensions_by_types([_ext_info(pkg)], {ExtensionType.SPLIT_STRATEGY}) == []


def test_filter_selects_multiple_types(tmp_path):
    loader = ExtensionLoader(extension_dirs=[tmp_path])
    a = _make_package(tmp_path, "a", extension_type="split_strategy")
    b = _make_package(tmp_path, "b", extension_type="tts_backend")
    c = _make_package(tmp_path, "c", extension_type="text_preprocessor")
    filtered = loader._filter_extensions_by_types(
        [_ext_info(a), _ext_info(b), _ext_info(c)],
        {ExtensionType.SPLIT_STRATEGY, ExtensionType.TTS_BACKEND},
    )
    assert _names(filtered) == ["a", "b"]


# ---------------------------------------------------------------------------
# active.py 按类型加载状态机
# ---------------------------------------------------------------------------


class _FakeLoader:
    def __init__(self) -> None:
        self.calls: list[set | None] = []
        self.instances: dict[str, object] = {}

    async def load_all_extensions(self, force: bool = False, types: set | None = None):
        self.calls.append(set(types) if types is not None else None)
        if types is None:
            self.instances = {}
        return self.instances

    def get_loaded_extensions(self):
        return dict(self.instances)


def test_active_loads_per_type_incrementally(monkeypatch):
    import src.extensions.active as active

    active.reset_active_extensions()
    fake = _FakeLoader()
    monkeypatch.setattr(active, "_gate", lambda: (True, ""))
    monkeypatch.setattr(active, "_build_loader", lambda: fake)

    # 首次请求 split_strategy：只按该类型加载
    assert active.get_active_extensions(ExtensionType.SPLIT_STRATEGY) == []
    assert fake.calls == [{ExtensionType.SPLIT_STRATEGY}]

    # 同类型重复请求：不再触发加载
    assert active.get_active_extensions(ExtensionType.SPLIT_STRATEGY) == []
    assert len(fake.calls) == 1

    # 后续请求另一类型：只加载该类型（增量）
    assert active.get_active_extensions(ExtensionType.AUDIO_CONVERTER) == []
    assert fake.calls[1] == {ExtensionType.AUDIO_CONVERTER}
    assert len(fake.calls) == 2

    # 同类型第二次（异步路径）同样不重复加载
    asyncio.run(active.aget_active_extensions(ExtensionType.AUDIO_CONVERTER))
    assert len(fake.calls) == 2

    # 全量加载后再请求任意类型都直接复用
    asyncio.run(active.load_active_extensions())
    assert len(fake.calls) == 3
    assert fake.calls[2] is None
    asyncio.run(active.aget_active_extensions(ExtensionType.TTS_BACKEND))
    assert len(fake.calls) == 3
    active.reset_active_extensions()


def test_active_gate_denied_marks_attempted(monkeypatch):
    import src.extensions.active as active

    active.reset_active_extensions()
    monkeypatch.setattr(active, "_gate", lambda: (False, "extensions.enabled=false"))
    assert active.get_active_extensions(ExtensionType.SPLIT_STRATEGY) == []
    assert active._full_attempted is True
    assert active._loader is None
    active.reset_active_extensions()


def test_active_load_failure_degrades(monkeypatch):
    import src.extensions.active as active

    active.reset_active_extensions()
    monkeypatch.setattr(active, "_gate", lambda: (True, ""))

    class _Boom:
        async def load_all_extensions(self, force: bool = False, types: set | None = None):
            raise RuntimeError("boom")

    monkeypatch.setattr(active, "_build_loader", lambda: _Boom())
    assert active.get_active_extensions(ExtensionType.SPLIT_STRATEGY) == []
    assert active._full_attempted is True
    assert active._loader is None
    active.reset_active_extensions()
