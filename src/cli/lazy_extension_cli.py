"""扩展 CLI 的轻量帮助注册（``--help`` 快速路径）。

背景
----
``ppc ext --help`` / ``ppc ext <name> --help`` 只需要 Typer 命令树即可渲染
帮助，但旧实现走完整扩展加载：导入扩展框架（loader/安全扫描 ~0.6 s）+
配置管理器（pydantic 全量 schema ~1.1 s）+ 三个扩展包运行时（含 fanqie 的
``downloader_network`` 等 ~1.7 s），单次帮助启动多花 3 s 以上。

本模块不导入扩展框架与配置管理器：

* 直接扫描扩展目录里的 ``manifest.yml`` 取名称/描述；
* 只加载各包的 ``cli.py``（仓库约定其模块顶层只依赖 typer，宿主 API 全部在
  回调函数体内延迟导入），并用轻量包桩避免执行扩展包 ``__init__.py``；
* 传入惰性扩展代理：``register_cli`` 仅闭包引用它，渲染帮助不会触发解析；
  真正执行回调时再经完整加载路径取真实扩展实例。

仅用于 ``--help``/无子命令场景；实际执行扩展子命令仍走完整加载路径。
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import logging
import re
import sys
import types
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def _project_root() -> Path:
    """轻量求项目根目录（不导入 ``src.utils.paths`` / ``src.extensions``）。

    与 :func:`src.utils.paths.get_project_root` 语义一致：frozen /
    Nuitka 编译产物取可执行文件所在目录，源码模式取仓库根。
    """
    main = sys.modules.get("__main__")
    if getattr(sys, "frozen", False) or (main is not None and hasattr(main, "__compiled__")):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def _as_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _extension_dirs_for_help() -> list[Path]:
    """按 ``config.yml`` 的 ``extensions`` 段解析扩展目录（轻量 YAML 读取）。

    与完整加载路径保持同一门禁：``enabled=false`` 或 ``auto_load=false``
    时返回空列表（此时 CLI 不会注册任何扩展子命令）。配置读取失败按默认
    （启用、``extensions`` 目录）处理，与 loader 的容错保持一致。
    """
    root = _project_root()
    raw_dirs: list[str] = ["extensions"]
    enabled = True
    auto_load = True
    cfg_file = root / "config.yml"
    try:
        loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
        ext_cfg = loaded.get("extensions") if isinstance(loaded, dict) else None
        if isinstance(ext_cfg, dict):
            enabled = _as_bool(ext_cfg.get("enabled", True))
            auto_load = _as_bool(ext_cfg.get("auto_load", True))
            dirs_value = ext_cfg.get("extension_dirs")
            if isinstance(dirs_value, list) and dirs_value:
                raw_dirs = [str(item) for item in dirs_value if item]
    except Exception as exc:  # noqa: BLE001 - 帮助路径读配置失败一律按默认
        logger.debug("读取扩展配置失败，按默认目录处理: %s", exc)

    if not enabled or not auto_load:
        return []

    resolved: list[Path] = []
    for raw in raw_dirs:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = root / path
        if path.is_dir():
            resolved.append(path)
    return resolved


def collect_lazy_cli_specs() -> list[dict[str, Any]]:
    """扫描扩展目录中带 ``cli.py`` 的扩展包（不导入任何扩展模块）。

    返回按名称排序的 ``{"name", "description", "path", "cli_path"}`` 列表。
    """
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for directory in _extension_dirs_for_help():
        try:
            entries = sorted(directory.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for subdir in entries:
            if not subdir.is_dir() or subdir.name.startswith((".", "_")):
                continue
            cli_path = subdir / "cli.py"
            manifest_path = subdir / "manifest.yml"
            if not cli_path.is_file():
                continue
            name = subdir.name
            description = ""
            if manifest_path.is_file():
                try:
                    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
                except Exception as exc:  # noqa: BLE001 - 单个坏 manifest 不阻断其它扩展
                    logger.debug("读取 manifest 失败 %s: %s", manifest_path, exc)
                    manifest = {}
                if isinstance(manifest, dict):
                    name = str(manifest.get("name") or name)
                    description = str(manifest.get("description") or "")
            if name in seen:
                continue
            seen.add(name)
            specs.append(
                {
                    "name": name,
                    "description": description or name,
                    "path": subdir,
                    "cli_path": cli_path,
                }
            )
    specs.sort(key=lambda item: item["name"])
    return specs


def _load_cli_module(spec: dict[str, Any], index: int) -> types.ModuleType:
    """以轻量包桩加载 ``cli.py``，不执行扩展包 ``__init__.py``。

    包桩注册到 ``sys.modules`` 并提供 ``__path__``，因此 cli 模块内回调
    中的相对导入（如 ``from .downloader_core import ...``）仍能解析到真实
    子模块；``--help`` 渲染不会调用回调，故这些相对导入不会在启动时发生。
    """
    pkg_dir: Path = spec["path"]
    safe = re.sub(r"\W", "_", pkg_dir.name) or f"ext{index}"
    stub_name = f"_ppc_lazy_ext_{index}_{safe}"
    if stub_name not in sys.modules:
        stub = types.ModuleType(stub_name)
        stub.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
        stub.__package__ = stub_name
        stub.__file__ = str(pkg_dir / "__init__.py")
        stub_spec = importlib.machinery.ModuleSpec(stub_name, loader=None, is_package=True)
        stub_spec.submodule_search_locations = [str(pkg_dir)]
        stub.__spec__ = stub_spec
        sys.modules[stub_name] = stub

    module_name = f"{stub_name}.cli"
    cli_spec = importlib.util.spec_from_file_location(module_name, spec["cli_path"])
    if cli_spec is None or cli_spec.loader is None:
        raise ImportError(f"无法加载扩展 CLI 模块: {spec['cli_path']}")
    module = importlib.util.module_from_spec(cli_spec)
    sys.modules[module_name] = module
    cli_spec.loader.exec_module(module)
    return module


class _LazyExtensionProxy:
    """帮助渲染期的扩展占位对象；属性访问时才走完整加载路径解析。"""

    def __init__(self, name: str) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_instance", None)

    def _resolve(self) -> Any:
        instance = object.__getattribute__(self, "_instance")
        if instance is None:
            from .typer_app import get_extension_loader

            loader = get_extension_loader()
            instance = loader.get_loaded_extensions().get(object.__getattribute__(self, "_name"))
            if instance is None:
                raise AttributeError(f"扩展 {self._name!r} 未加载")
            object.__setattr__(self, "_instance", instance)
        return instance

    def __getattr__(self, item: str) -> Any:
        return getattr(self._resolve(), item)

    def __repr__(self) -> str:
        return f"<LazyExtensionProxy {object.__getattribute__(self, '_name')}>"


def register_extension_cli_apps_lazy(app: Any) -> None:
    """轻量注册扩展 CLI 子命令（仅渲染帮助用，不加载扩展运行时）。"""
    import typer

    from .commands.ext import ext_app

    for index, spec in enumerate(collect_lazy_cli_specs()):
        name = spec["name"]
        try:
            cli_module = _load_cli_module(spec, index)
            register_cli = getattr(cli_module, "register_cli", None)
            if not callable(register_cli):
                continue
            sub_app = typer.Typer(
                name=name,
                help=spec["description"],
                add_completion=False,
            )
            register_cli(sub_app, _LazyExtensionProxy(name))
            ext_app.add_typer(sub_app, name=name)
        except Exception as exc:  # noqa: BLE001 - 单个扩展 CLI 注册失败不阻断帮助
            logger.warning("Failed to register CLI for extension %s: %s", name, exc)
