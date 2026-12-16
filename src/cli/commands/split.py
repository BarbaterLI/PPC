"""分割命令实现 - 文本文件章节分割"""

import json
from pathlib import Path

from src.cli.output import get_output

from ...config import ConfigManager, CustomRule, get_preset, get_preset_names
from ...core.exceptions import CLIError
from ...core.exceptions import ErrorCodes as E
from ...executors import SplitterExecutor
from ._async_runner import run_cli_async


def parse_custom_rules(rules_input: str) -> list[CustomRule]:
    """解析自定义规则输入（JSON 字符串或文件路径）"""
    if not rules_input:
        return []

    rules_input = rules_input.strip()

    if rules_input.startswith("["):
        try:
            rules_data = json.loads(rules_input)
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON解析失败: {e}") from None
    else:
        path = Path(rules_input)
        if not path.exists():
            raise ValueError(f"规则文件不存在: {path}")
        try:
            with path.open("r", encoding="utf-8") as f:
                rules_data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON文件解析失败: {e}") from None
    if not isinstance(rules_data, list):
        raise ValueError("规则必须是JSON数组格式")

    rules = []
    for i, rule_data in enumerate(rules_data):
        try:
            rule = CustomRule(**rule_data)
            rules.append(rule)
        except Exception as e:
            raise ValueError(f"规则[{i}]配置错误: {e}") from None
    return rules


def _print_report(output, report: dict) -> None:
    """打印切分诊断报告（置信度 / 问题分类 / 序号缺口 / 被丢弃章节 / 清洗统计）。

    设计原则参照 zh-chapter-splitter 的「nothing is silently deleted」：
    被丢弃的章节、被剔除的目录与广告行都必须让用户看见，而不是只写日志。
    """
    if not report:
        return

    dims = report.get("dimensions") or {}
    rows = [
        ["置信度", f"{report.get('confidence', 0):.3f}"],
        ["问题分类", str(report.get("problem_label", "ok"))],
        ["选用预设", str(report.get("preset", ""))],
    ]
    if dims:
        rows.append(
            [
                "五维评分",
                " ".join(f"{k}={v:.2f}" for k, v in dims.items()),
            ]
        )
    cleaning = report.get("cleaning") or {}
    if cleaning:
        rows.append(
            [
                "清洗统计",
                f"目录 {cleaning.get('toc_removed', 0)} 行 / "
                f"广告 {cleaning.get('ad_removed', 0)} 行 / "
                f"乱码 {cleaning.get('mojibake_removed', 0)} 行",
            ]
        )

    output.print_table(["指标", "值"], rows, title="切分诊断")

    dropped = report.get("dropped_chapters") or []
    if dropped:
        drop_rows = [[d.get("title", ""), str(d.get("length", 0)), str(d.get("reason", ""))] for d in dropped]
        output.print_table(["被丢弃章节", "正文字数", "原因"], drop_rows, title="注意：以下章节未写入")
        output.info("如需保留短章，可设 split.keep_short_numbered_chapters=true 或调低 split.min_chapter_length")

    gaps = report.get("ordinal_gaps") or []
    if gaps:
        gap_rows = [[str(g.get("index", "")), str(g.get("from", "")), str(g.get("to", ""))] for g in gaps[:10]]
        output.print_table(["章节序号", "上一序号", "本序号"], gap_rows, title="序号断档（可能是真实跳号，请复核）")


def handle_split(
    input_file: Path,
    output_dir: Path | None,
    preset: str,
    custom_rules: str | None = None,
    add_title_separator: bool | None = None,
    hierarchical: bool = False,
    strict: bool = False,
    preview: bool = False,
):
    """处理分割命令"""
    output = get_output()

    config_manager = ConfigManager()

    if preset in get_preset_names():
        config = get_preset(preset) if preset != "balanced" else config_manager.get_config()
    else:
        config = get_preset("balanced")
        config.split.preset = preset

    if add_title_separator is not None:
        config.split.add_title_separator = add_title_separator

    if hierarchical:
        config.split.hierarchical_split = hierarchical

    if output_dir is None:
        output_dir = input_file.with_name(f"{input_file.stem}_chapters")

    config_details = {
        "输入文件": str(input_file),
        "输出目录": str(output_dir),
        "预设": config.split.preset,
        "添加标题分隔符": "是" if config.split.add_title_separator else "否",
    }

    if hierarchical:
        config_details["层级分割"] = "启用"

    if custom_rules:
        try:
            custom_rules_list = parse_custom_rules(custom_rules)
            config_details["自定义规则"] = f"{len(custom_rules_list)} 个"

            rules_preview = []
            for rule in custom_rules_list[:3]:
                rules_preview.append(f"{rule.name} (priority={rule.priority})")
            if len(custom_rules_list) > 3:
                rules_preview.append(f"... 还有 {len(custom_rules_list) - 3} 个")

            config_details["规则预览"] = ", ".join(rules_preview)
        except ValueError as e:
            raise CLIError(
                E.E_CONFIG_INVALID,
                f"解析自定义规则失败: {e}",
                hint="请检查 JSON 格式是否正确或文件路径是否存在",
            ) from None

    if not input_file.exists():
        raise CLIError(
            E.E_INPUT_NOT_FOUND,
            f"输入文件不存在: {input_file}",
            hint="请检查路径是否正确,或使用绝对路径",
        )

    # 空输入友好处理 (Spec 9)
    try:
        if input_file.stat().st_size == 0:
            msg = f"Input file is empty: {input_file}. Nothing to do."
            if strict:
                raise CLIError(
                    E.E_INPUT_EMPTY,
                    msg,
                    hint="Remove --strict to allow empty input",
                )
            output.info(msg)
            return
    except OSError:
        # input_file 已被 existence check 覆盖,stat 失败意味着别的问题
        pass

    # 预览模式：只切分不落盘，便于先确认边界再决定是否写文件
    if preview:
        async def run_preview():
            async with SplitterExecutor(
                config, custom_rules=custom_rules_list if "custom_rules_list" in locals() else []
            ) as executor:
                result = await executor.preview(input_file)
                if not result.success:
                    raise CLIError(
                        E.E_BUSINESS,
                        f"预览失败: {result.error}",
                        hint="使用 --verbose 查看详细错误信息",
                    )
                payload = result.data or {}
                rows = [
                    [str(c["index"]), c["title"], str(c["length"])]
                    for c in payload.get("chapters", [])
                ]
                output.print_table(["序号", "章节标题", "正文字数"], rows, title="章节预览（未写入文件）")
                _print_report(output, payload.get("report") or {})
                return True

        run_cli_async(run_preview(), failure_message="预览未成功,请查看上文错误")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    for key, value in config_details.items():
        output.detail(f"{key}: {value}")

    async def run_split():
        async with SplitterExecutor(
            config, custom_rules=custom_rules_list if "custom_rules_list" in locals() else []
        ) as executor:
            result = await executor.execute(input_file, output_dir)

            if result.success:
                chapter_count = len(result.data)

                summary_rows = [
                    ["输入文件", input_file.name],
                    ["输出目录", output_dir.name],
                    ["章节数量", chapter_count],
                    ["总用时", f"{result.metrics.duration:.1f}s"],
                ]
                if chapter_count > 0:
                    avg_size = sum(f.stat().st_size for f in result.data[:10]) / min(10, chapter_count)
                    summary_rows.append(["平均章节大小", f"{avg_size / 1024:.1f} KB"])

                output.print_panel("分割完成", title="完成", style="success")
                output.print_table(["指标", "值"], summary_rows, title="汇总")

                if chapter_count > 0:
                    headers = ["序号", "文件名", "大小"]
                    rows = []
                    for i, chapter_file in enumerate(result.data[:5], 1):
                        size_kb = chapter_file.stat().st_size / 1024
                        rows.append([str(i), chapter_file.name, f"{size_kb:.1f} KB"])
                    output.print_table(headers, rows, title="前5 个章节")

                    if chapter_count > 5:
                        output.info(f"... 还有 {chapter_count - 5} 个章节")

                # Show volume stats if hierarchical mode
                volume_stats = executor.get_volume_stats()
                if volume_stats:
                    headers = ["序号", "卷名", "章节数"]
                    rows = [[str(vol["index"]), vol["title"], str(vol["chapter_count"])] for vol in volume_stats]
                    output.print_table(headers, rows, title="卷信息")

                _print_report(output, getattr(executor, "last_report", None))

            else:
                raise CLIError(
                    E.E_BUSINESS,
                    f"分割失败: {result.error}",
                    hint="使用 --verbose 查看详细错误信息",
                )

            return result.success

    run_cli_async(
        run_split(),
        failure_message="分割未成功,请查看上文错误",
    )
