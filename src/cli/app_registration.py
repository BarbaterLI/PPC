"""子应用注册 - ext 子命令的注册逻辑（失败不阻塞主流程）。"""

import logging
from functools import lru_cache

import typer

logger = logging.getLogger(__name__)


def register_ext_app(app) -> None:
    """注册 ext 子应用（不加载扩展，仅注册内置 ext 命令）。"""
    from .commands.ext import ext_app

    app.add_typer(ext_app, name="ext")


def register_extension_cli_apps(app, get_loader) -> None:
    """加载扩展并注册其 CLI 子命令到 ext_app。

    仅在用户实际调用 ext 命令时执行，避免 --help 等场景触发安全扫描。
    """
    from .commands.ext import ext_app

    loader = get_loader()
    for ext in loader.get_cli_extensions():
        try:
            sub_app = typer.Typer(
                name=ext.metadata.name,
                help=ext.metadata.description or ext.metadata.name,
                add_completion=False,
            )
            ext.register_cli(sub_app)
            ext_app.add_typer(sub_app, name=ext.metadata.name)
        except Exception as e:
            logger.warning(f"Failed to register CLI for extension {ext.metadata.name}: {e}")


def is_ext_invocation(args: list[str]) -> bool:
    """判断参数是否指向 ext 命令（而非 --help、convert 等）。"""
    for arg in args:
        if not arg.startswith("-"):
            return arg == "ext"
    return False


@lru_cache(maxsize=1)
def _builtin_ext_commands() -> frozenset[str]:
    """内置 ``ppc ext`` 子命令名（只 import 轻量的 ext 命令模块）。"""
    from .commands.ext import ext_app

    return frozenset(
        str(cmd.name)
        for cmd in ext_app.registered_commands
        if getattr(cmd, "name", None)
    )


def ext_cli_mode(args: list[str]) -> str:
    """判定 ``ext`` 调用所需的扩展 CLI 注册方式。

    返回:
        ``"none"``: 非 ext 调用，或内置 ext 子命令（install/uninstall/list/
        info/create 等，不需要扩展子命令，也不应为此加载扩展）；
        ``"lazy"``: 仅渲染帮助（``ext --help`` / 裸 ``ext`` / 扩展子命令带
        ``--help``），走轻量 CLI 模块注册；
        ``"full"``: 实际执行扩展子命令，需要完整加载扩展运行时。
    """
    positionals = [arg for arg in args if not arg.startswith("-")]
    if not positionals or positionals[0] != "ext":
        return "none"
    subcommand = positionals[1] if len(positionals) > 1 else None
    if subcommand is None:
        return "lazy"
    if subcommand in _builtin_ext_commands():
        return "none"
    if any(arg in ("-h", "--help") for arg in args):
        return "lazy"
    return "full"
