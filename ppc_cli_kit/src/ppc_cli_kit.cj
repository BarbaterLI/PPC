package ppc_cli_kit

/*
 * ppc_cli_kit —— 命令行框架（M1 / T1.3）。
 *
 * 提供参数规格描述、argv 解析、命令注册表、层级帮助渲染、
 * 品牌署名与退出码常量，作为 ppc 主入口（Typer 风格）的底座。
 *
 * 模块划分（对齐 Python: src/cli/）：
 *   - spec.cj        参数/命令规格         对齐 typer_app.py 与 commands/ 各命令
 *   - parser.cj      argv 解析             对齐 click/typer 的解析语义
 *   - registry.cj    命令注册与分发        对齐 app_registration.py 与 typer add_typer
 *   - help.cj        帮助渲染              对齐 typer --help 的层级结构
 *   - branding.cj    版本署名              对齐 branding.py 与 version.py
 *   - exit_codes.cj  退出码                对齐 core/exceptions.py 的退出码规约
 *   - builtin_commands.cj  内置命令骨架（命令体为 TODO 空实现）
 */
