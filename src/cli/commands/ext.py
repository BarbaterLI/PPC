"""扩展包管理 CLI 命令。"""

from pathlib import Path

import typer

from ...core.exceptions import CLIError
from ...core.exceptions import ErrorCodes as E

ext_app = typer.Typer(
    name="ext",
    help="扩展包管理（安装/卸载/列表/信息/创建）",
    add_completion=False,
    rich_markup_mode="rich",
)


@ext_app.command("install")
def ext_install(
    zip_path: Path = typer.Argument(..., help="扩展包路径（.ppcext.zip）"),
    force: bool = typer.Option(False, "--force", "-f", help="强制覆盖安装"),
):
    """安装扩展包

    从 .ppcext.zip 文件安装扩展到 extensions/ 目录。

    Examples:
        ppc ext install my_ext.ppcext.zip
        ppc ext install my_ext.ppcext.zip --force
    """
    from src.cli.output import get_output
    from src.extensions.package import ExtensionPackageManager

    output = get_output()

    if not zip_path.exists():
        raise CLIError(
            E.E_INPUT_NOT_FOUND,
            f"文件不存在: {zip_path}",
            hint="请检查路径是否正确",
        )

    manager = ExtensionPackageManager()
    result = manager.install_package(zip_path, force=force)

    if result["success"]:
        output.success_panel(
            "扩展安装成功",
            title="完成",
            details={
                "名称": result["name"],
                "版本": result["version"],
                "路径": f"extensions/{result['name']}/",
            },
        )
    else:
        raise CLIError(
            E.E_BUSINESS,
            f"安装失败: {result.get('error', '未知错误')}",
            hint="使用 --verbose 查看详细错误信息,或检查 zip 完整性",
        )


@ext_app.command("uninstall")
def ext_uninstall(
    name: str = typer.Argument(..., help="扩展名称"),
    force: bool = typer.Option(False, "--force", "-f", help="强制卸载（忽略依赖警告）"),
):
    """卸载扩展包

    Examples:
        ppc ext uninstall my_extension
        ppc ext uninstall my_extension --force
    """
    from src.cli.output import get_output
    from src.extensions.package import ExtensionPackageManager

    output = get_output()

    manager = ExtensionPackageManager()
    result = manager.uninstall_package(name, force=force)

    if result["success"]:
        output.success(f"扩展已卸载: {name}")
    else:
        raise CLIError(
            E.E_BUSINESS,
            f"卸载失败: {result.get('error', '未知错误')}",
            hint="如有依赖,可加 --force 强制卸载",
        )


@ext_app.command("list")
def ext_list():
    """列出已安装的扩展包和已加载的内置扩展

    默认以 Rich 表格输出;``--json`` 输出单行 JSON 数组,便于脚本消费。

    Examples:
        ppc ext list
        ppc --json ext list
        ppc --json ext list | jq '.[].name'
    """
    from src.cli.output import get_output

    output = get_output()
    records = collect_extension_records()
    headers = ["Name", "Version", "Type", "Description"]
    rows = [[r["name"], r["version"], r["type"], r["description"]] for r in records]
    output.print_table(headers, rows, title=f"已安装扩展 ({len(records)})", json_data=records)


def collect_extension_records() -> list[dict]:
    """收集扩展列表记录（按 name 去重）。

    内置扩展同时存在于 ``extensions/`` 目录（被当作"扩展包"扫描到）与 loader
    的已加载集合中。旧实现两处都无条件 append，导致 ``ppc ext list`` 把每个
    内置扩展列两遍（实测 3 个扩展显示成 6 行，且前半数行 Description 为空——
    目录扫描读不到 manifest 的 description）。此处按 name 去重，重复项只补齐
    字段，不新增行。

    抽成独立函数是为了让去重逻辑可被单元测试直接断言（旧实现只能在
    ``ext_list`` 内打印，无法测）。
    """
    from src.extensions.package import ExtensionPackageManager

    records: list[dict] = []
    by_name: dict[str, dict] = {}

    # 已安装的扩展包
    manager = ExtensionPackageManager()
    for pkg in manager.list_packages():
        name = pkg.get("name", "")
        record = {
            "name": name,
            "version": pkg.get("version", ""),
            "type": pkg.get("type", "unknown"),
            "description": pkg.get("description") or "",
            "enabled": bool(pkg.get("enabled", True)),
            "source": "package",
        }
        by_name[name] = record
        records.append(record)

    # 已加载的内置扩展
    try:
        from src.cli.typer_app import get_extension_loader

        loader = get_extension_loader()
        for ext in loader.get_loaded_extensions().values():
            name = ext.metadata.name
            description = ext.metadata.description or ""
            existing = by_name.get(name)
            if existing is not None:
                # 已由目录扫描列出：只补齐它拿不到的字段，不新增重复行。
                if not existing["description"]:
                    existing["description"] = description
                if not existing["version"]:
                    existing["version"] = ext.metadata.version
                continue
            record = {
                "name": name,
                "version": ext.metadata.version,
                "type": ext.metadata.extension_type.value if ext.metadata.extension_type else "unknown",
                "description": description,
                "enabled": True,
                "source": "builtin",
            }
            by_name[name] = record
            records.append(record)
    except Exception:
        pass

    return records


@ext_app.command("info")
def ext_info(
    name: str = typer.Argument(..., help="扩展名称"),
):
    """查看扩展详细信息

    Examples:
        ppc ext info my_extension
    """
    from src.cli.output import get_output
    from src.extensions.package import ExtensionPackageManager

    output = get_output()

    manager = ExtensionPackageManager()
    info = manager.get_package_info(name)

    if info is None:
        raise CLIError(
            E.E_INPUT_NOT_FOUND,
            f"扩展 '{name}' 未安装",
            hint="使用 'ppc ext list' 查看已安装扩展",
        )

    details = {
        "扩展": info["name"],
        "版本": info.get("version", "未知"),
        "描述": info.get("description", "无"),
        "作者": info.get("author", "未知"),
        "类型": info.get("extension_type", "未知"),
        "路径": info.get("path", "未知"),
        "入口": info.get("entry", "未知"),
    }

    deps = info.get("dependencies", [])
    if deps:
        details["依赖"] = ", ".join(deps)

    tags = info.get("tags", [])
    if tags:
        details["标签"] = ", ".join(tags)

    output.success_panel(
        f"扩展详情: {info['name']}",
        title="信息",
        details=details,
    )

    files = info.get("files", [])
    if files:
        output.info("文件列表:")
        for f in files:
            output.info(f"  {f}")


@ext_app.command("create")
def ext_create(
    name: str = typer.Argument(..., help="扩展名称（小写+下划线）"),
    output_dir: Path | None = typer.Option(None, "--output", "-o", help="输出目录（默认当前目录）"),
):
    """创建扩展包模板

    生成扩展包脚手架文件并打包为 .ppcext.zip。

    Examples:
        ppc ext create my_extension
        ppc ext create my_extension -o ./my_projects
    """
    from src.cli.output import get_output
    from src.extensions.package import ExtensionPackageManager

    output = get_output()

    manager = ExtensionPackageManager()
    try:
        zip_path = manager.create_template(name, output_dir)
        output.success_panel(
            "扩展包模板已创建",
            title="完成",
            details={"路径": str(zip_path)},
        )
        output.info(f"提示: 编辑模板文件后，使用 ppc ext install {zip_path.name} 安装")
    except Exception as e:
        raise CLIError(
            E.E_BUSINESS,
            f"创建失败: {e}",
            hint="使用 --verbose 查看详细错误信息",
        ) from e
