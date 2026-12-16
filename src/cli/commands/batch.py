"""批量命令实现 - 文件归档、重新分批与解散批次"""

from datetime import datetime
from pathlib import Path

from src.cli.output import get_output

from ...config import ConfigManager
from ...core.exceptions import CLIError
from ...core.exceptions import ErrorCodes as E
from ...executors import BatcherExecutor
from ...executors.batcher_components import FileCollector
from ._async_runner import run_cli_async


def handle_batch(
    source_dir: Path,
    batch_size: int,
    dry_run: bool,
    group_by_volume: bool = False,
    strict: bool = False,
    unbatch: bool = False,
):
    """处理批量命令

    - 默认：把源目录中的音频文件分批移入 ``batches/batch_*``（支持重读已分批
      目录：既有批次目录内的文件也会纳入重新分批）；
    - ``group_by_volume``：按卷打包 ``archives/<卷名>.zip``（不移动原文件）；
    - ``unbatch``：解散已有批次，把 ``batches/batch_*`` 内文件移回源目录。
    """
    output = get_output()

    if unbatch and group_by_volume:
        raise CLIError(
            E.E_BUSINESS,
            "--unbatch 与 --group-by-volume 互斥",
            hint="解散批次仅针对 batches/batch_* 目录；按卷归档生成 ZIP 且不移动原文件，无需解散",
        )

    config_manager = ConfigManager()
    config = config_manager.get_config()

    if batch_size:
        config.batch.max_files_per_batch = batch_size

    config_details: dict[str, str] = {"源目录": str(source_dir)}
    if unbatch:
        config_details["模式"] = "解散预览" if dry_run else "解散批次"
    else:
        config_details["批次大小"] = f"{config.batch.max_files_per_batch} 文件"
        config_details["模式"] = "预览" if dry_run else "执行"
        if group_by_volume:
            config_details["归档方式"] = "按卷归档"

    for key, value in config_details.items():
        output.detail(f"{key}: {value}")

    if not source_dir.exists():
        raise CLIError(
            E.E_INPUT_NOT_FOUND,
            f"源目录不存在: {source_dir}",
            hint="请检查路径是否正确,或使用绝对路径",
        )

    if not unbatch and not group_by_volume:
        # 空输入友好处理 (Spec 9)：FileCollector 同时读取顶层与曾 batch 过的
        # batches/batch_* 子目录，避免已归档目录被误报"未找到音频文件"。
        # 按卷归档的音频在各卷子目录内，由执行器的卷结构检测负责（不能在此按
        # 顶层 glob 判空，否则 volume 结构目录会被误报空输入）。
        audio_files = FileCollector().collect(source_dir)
        if not audio_files:
            msg = f"未找到音频文件（.mp3 等）in {source_dir}. Nothing to do."
            if strict:
                raise CLIError(
                    E.E_INPUT_EMPTY,
                    msg,
                    hint="Remove --strict to allow empty input",
                )
            output.info(msg)
            return

    async def run_batch():
        async with BatcherExecutor(config) as executor:
            if unbatch:
                result = await executor.dissolve(source_dir, dry_run=dry_run)
                if not result.success:
                    if result.error_code == E.NO_FILES.value and not strict:
                        output.info(result.error or "未找到可解散的批次目录")
                        return True
                    raise CLIError(
                        E.E_BUSINESS,
                        f"解散失败: {result.error}",
                        hint="请确认存在 batches/batch_* 批次目录，且源目录没有同名文件阻止还原",
                    )

                restored = result.data or []
                metrics = result.metrics
                total_size = metrics.bytes_processed if metrics else 0
                duration = metrics.duration if metrics else 0.0
                batch_dir_count = metrics.request_count if metrics else 0

                summary_rows = [
                    ["恢复文件数", len(restored)],
                    ["涉及批次目录", batch_dir_count],
                    ["总大小", f"{total_size / 1024 / 1024:.2f} MB"],
                    ["总用时", f"{duration:.1f}s"],
                ]
                output.print_panel(
                    "解散预览完成" if dry_run else "批次已解散",
                    title="解散预览" if dry_run else "解散批次",
                    style="success",
                )
                output.print_table(["指标", "值"], summary_rows, title="汇总")

                if restored:
                    restore_rows = [[str(i), path.name] for i, path in enumerate(restored[:10], 1)]
                    output.print_table(["序号", "恢复文件名"], restore_rows, title="恢复文件 (前10 项)")
                    if len(restored) > 10:
                        output.info(f"... 还有 {len(restored) - 10} 个文件")

                if dry_run:
                    output.warning_panel(
                        "预览模式：未实际移动文件或删除批次目录",
                        title="预览",
                        suggestion="移除 --dry-run 参数以执行解散",
                    )

                output.info(f"报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                return True

            if dry_run:
                if group_by_volume:
                    output_dir = source_dir / "archives"
                    result = await executor.dry_run_group_by_volume(source_dir, output_dir)
                    plan_kind = "volume_preview"
                else:
                    result = await executor.dry_run(source_dir)
                    plan_kind = "batch"
            elif group_by_volume:
                output_dir = source_dir / "archives"
                result = await executor.group_by_volume(source_dir, output_dir)
                plan_kind = "volume_archives"
            else:
                output_dir = source_dir / "batches"
                result = await executor.execute(source_dir, output_dir)
                plan_kind = "batch"

            if result.success:
                if plan_kind == "volume_preview":
                    plans = result.data or []
                    total_size = sum(plan.total_size for plan in plans)
                    total_files = sum(len(plan.files) for plan in plans)
                    summary_rows = [
                        ["卷数量", len(plans)],
                        ["文件总数", total_files],
                        ["总大小", f"{total_size / 1024 / 1024:.2f} MB"],
                    ]
                    output.print_panel("按卷归档预览完成", title="按卷归档预览", style="success")
                    output.print_table(["指标", "值"], summary_rows, title="汇总")

                    if plans:
                        plan_rows = [
                            [
                                str(i),
                                plan.archive_path.name,
                                str(len(plan.files)),
                                f"{plan.total_size / 1024 / 1024:.2f} MB",
                            ]
                            for i, plan in enumerate(plans[:10], 1)
                        ]
                        output.print_table(
                            ["序号", "目标归档", "文件数", "大小"],
                            plan_rows,
                            title="按卷计划 (前10 项)",
                        )
                        if len(plans) > 10:
                            output.info(f"... 还有 {len(plans) - 10} 个卷")

                    output.warning_panel(
                        "预览模式：未实际创建归档文件",
                        title="预览",
                        suggestion="移除 --dry-run 参数以执行实际操作",
                    )
                    output.info(f"报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                elif plan_kind == "volume_archives":
                    archives = result.data
                    archive_count = len(archives)

                    total_size = sum(archive.stat().st_size for archive in archives)
                    duration = result.metrics.duration if result.metrics else 0.0
                    summary_rows = [
                        ["归档文件数量", archive_count],
                        ["总大小", f"{total_size / 1024:.1f} KB"],
                        ["总用时", f"{duration:.1f}s"],
                    ]

                    output.print_panel("按卷归档完成", title="按卷归档", style="success")
                    output.print_table(["指标", "值"], summary_rows, title="汇总")

                    if archive_count > 0:
                        archive_rows = [
                            [str(i), archive.name, f"{archive.stat().st_size / 1024:.1f} KB"]
                            for i, archive in enumerate(archives, 1)
                        ]
                        output.print_table(
                            ["序号", "归档名", "大小"],
                            archive_rows,
                            title="归档文件",
                        )

                    output.info(f"报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                else:
                    batches = result.data
                    batch_count = len(batches)

                    total_files = sum(len(batch.files) for batch in batches)
                    total_size = sum(batch.total_size for batch in batches)
                    avg_files = f"{total_files / batch_count:.1f}" if batch_count > 0 else "0"

                    summary_rows = [
                        ["批次数量", batch_count],
                        ["文件总数", total_files],
                        ["总大小", f"{total_size / 1024 / 1024:.2f} MB"],
                        ["平均每批文件", avg_files],
                        ["总用时", f"{result.metrics.duration if result.metrics else 0.0:.1f}s"],
                    ]

                    output.print_panel("批次规划完成", title="批次规划", style="success")
                    output.print_table(["指标", "值"], summary_rows, title="汇总")

                    if batch_count > 0:
                        batch_rows = [
                            [str(i), batch.name, str(len(batch.files)), f"{batch.total_size / 1024 / 1024:.2f} MB"]
                            for i, batch in enumerate(batches[:10], 1)
                        ]
                        output.print_table(
                            ["序号", "批次名", "文件数", "大小"],
                            batch_rows,
                            title="批次详情 (前10 项)",
                        )

                        if batch_count > 10:
                            output.info(f"... 还有 {batch_count - 10} 个批次")

                    if dry_run:
                        output.warning_panel(
                            "预览模式：未实际创建批次文件",
                            title="预览",
                            suggestion="移除 --dry-run 参数以执行实际操作",
                        )
            else:
                raise CLIError(
                    E.E_BUSINESS,
                    f"规划失败: {result.error}",
                    hint="请检查源目录是否有读取权限且包含有效文件",
                )

            return result.success

    run_cli_async(
        run_batch(),
        failure_message="批量归档未成功,请查看上文错误",
    )
