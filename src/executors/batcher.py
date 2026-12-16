"""批处理执行器
负责文件批量归档处理

``BatcherExecutor`` 为门面：文件收集 / 批次规划 / 归档写入 / 卷结构检测
分别由 :mod:`src.executors.batcher_components` 中的组件承担。
"""

import logging
import time
from collections import Counter
from pathlib import Path

from ..config import PPCConfig
from ..core.exceptions import ErrorCodes
from ..reliability import (
    ExecutionMetrics,
    Result,
    RetryConfig,
    RetryPolicy,
)
from .base_mixins import BatchExecutor
from .batcher_components import (
    AUDIO_PATTERNS,
    BATCHES_DIRNAME,
    ArchiveWriter,
    BatchConflictError,
    BatchDissolver,
    BatchInfo,
    BatchPlanner,
    FileCollector,
    VolumeArchivePlan,
    VolumeDetector,
    prune_empty_batch_dirs,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AUDIO_PATTERNS",
    "BatcherExecutor",
    "BatchInfo",
]


class BatcherExecutor(BatchExecutor):
    """批处理执行器"""

    def __init__(self, config: PPCConfig | None = None, retry_config: RetryConfig | None = None):
        retry_policy = None
        if retry_config:
            retry_policy = RetryPolicy(
                max_retries=retry_config.max_retries,
                base_delay=retry_config.base_delay,
                max_delay=retry_config.max_delay,
                exponential_base=retry_config.exponential_base,
                jitter=0.1 if retry_config.jitter else 0.0,
            )
        super().__init__(config, retry_policy)
        self._batch_size = 95 * 1024 * 1024
        self._collector = FileCollector()
        self._archive_writer = ArchiveWriter()
        self._volume_detector = VolumeDetector(self._archive_writer)
        self._dissolver = BatchDissolver()
        self._planner: BatchPlanner | None = None

    async def initialize(self):
        """初始化批处理执行器"""
        self._batch_size = self.config.batch.max_size_mb * 1024 * 1024
        self._planner = BatchPlanner(self._batch_size, self.config.batch.max_files_per_batch, self._collector)
        self._initialized = True
        logger.info(f"批处理执行器初始化完成，批次大小: {self.config.batch.max_size_mb}MB")

    async def cleanup(self):
        """清理批处理执行器"""
        self._initialized = False
        logger.info("批处理执行器已清理")

    async def execute(
        self, input_dir: Path, output_dir: Path, pattern: str | tuple[str, ...] = AUDIO_PATTERNS
    ) -> Result[list[BatchInfo]]:
        """执行批量归档"""
        self._check_initialized()
        start_time = time.time()

        try:
            if not input_dir.exists():
                return Result.fail(error=f"输入目录不存在: {input_dir}", error_code=ErrorCodes.DIR_NOT_FOUND.value)

            files = self._collector.collect(input_dir, pattern)

            if not files:
                return Result.fail(error="未找到符合格式的文件", error_code=ErrorCodes.NO_FILES.value)

            batches = self._planner.plan(files)

            # 重复的同名文件会在同一批次目录里互相覆盖（常见于曾 batch 过的目录
            # 里又出现同名顶层文件）：开始移动前先拦截，避免半途失败造成部分移动。
            name_counts = Counter(f.name for batch in batches for f in batch.files)
            duplicates = sorted(name for name, count in name_counts.items() if count > 1)
            if duplicates:
                preview = ", ".join(duplicates[:5])
                more = f" 等共 {len(duplicates)} 个" if len(duplicates) > 5 else ""
                return Result.fail(
                    error=f"存在同名文件，无法归档: {preview}{more}",
                    error_code=ErrorCodes.BATCH_FAILED.value,
                )

            output_dir.mkdir(parents=True, exist_ok=True)

            batch_results = []
            for batch in batches:
                result = await self._archive_writer.create_batch(batch, output_dir)
                batch_results.append(result)

            # 重新分批后，被移空的旧批次目录（以及空的 batches 根目录）需要清理。
            prune_empty_batch_dirs(output_dir)
            input_batches = input_dir / BATCHES_DIRNAME
            if input_batches != output_dir:
                prune_empty_batch_dirs(input_batches)

            metrics = ExecutionMetrics(
                duration=time.time() - start_time,
                bytes_processed=sum(b.total_size for b in batch_results),
                request_count=len(batch_results),
            )

            return Result.ok(batch_results, metrics)

        except Exception as e:
            logger.error(f"批处理执行失败: {e}")
            return Result.fail(error=str(e), error_code=ErrorCodes.BATCH_FAILED.value)

    async def create_zip_archive(
        self, input_dir: Path, output_path: Path, pattern: str | tuple[str, ...] = AUDIO_PATTERNS
    ) -> Result[list[Path]]:
        """创建ZIP归档"""
        self._check_initialized()
        start_time = time.time()

        try:
            # 遍历模式收集文件（支持单个模式或音频扩展列表）
            files = []
            for pat in self._collector.normalize_patterns(pattern):
                files.extend(input_dir.glob(pat))

            if not files:
                return Result.fail(error="未找到文件", error_code=ErrorCodes.NO_FILES.value)

            output_path.parent.mkdir(parents=True, exist_ok=True)

            created_archives, current_size = await self._archive_writer.create_zip_archives(
                files, output_path, self._batch_size
            )

            metrics = ExecutionMetrics(
                duration=time.time() - start_time, bytes_processed=current_size, request_count=len(files)
            )

            return Result.ok(created_archives, metrics)

        except Exception as e:
            logger.error(f"创建归档失败: {e}")
            return Result.fail(error=str(e), error_code=ErrorCodes.ARCHIVE_FAILED.value)

    async def dry_run(self, input_dir: Path, pattern: str | tuple[str, ...] = AUDIO_PATTERNS) -> Result[list[BatchInfo]]:
        """预览批次规划"""
        self._check_initialized()
        start_time = time.time()

        files = self._collector.collect(input_dir, pattern)

        if not files:
            return Result.fail(error="未找到符合格式的文件", error_code=ErrorCodes.NO_FILES.value)

        batches = self._planner.plan(files)
        metrics = ExecutionMetrics(
            duration=time.time() - start_time,
            bytes_processed=sum(b.total_size for b in batches),
            request_count=len(batches),
        )
        return Result.ok(batches, metrics)

    async def dry_run_group_by_volume(
        self, input_dir: Path, output_dir: Path
    ) -> Result[list[VolumeArchivePlan]]:
        """预览按卷归档（只列出将打包的卷与目标 ZIP，不写文件）。"""
        self._check_initialized()

        try:
            if not input_dir.exists():
                return Result.fail(error=f"输入目录不存在: {input_dir}", error_code=ErrorCodes.DIR_NOT_FOUND.value)

            if not self.is_volume_structure(input_dir):
                return Result.fail(
                    error="未检测到卷-章结构，请使用普通批次归档", error_code=ErrorCodes.NOT_VOLUME_STRUCTURE.value
                )

            return Result.ok(self._volume_detector.plan_archives(input_dir, output_dir))

        except Exception as e:
            logger.error(f"预览按卷归档失败: {e}")
            return Result.fail(error=str(e), error_code=ErrorCodes.GROUP_BY_VOLUME_FAILED.value)

    def is_volume_structure(self, input_dir: Path) -> bool:
        """检测目录是否为卷-章结构（包含至少2个子目录，每个子目录有章节文件）"""
        return self._volume_detector.is_volume_structure(input_dir)

    async def dissolve(self, input_dir: Path, dry_run: bool = False) -> Result[list[Path]]:
        """解散已有批次：把 ``batches/batch_*`` 内的文件移回源目录并清理空批次目录。

        ``dry_run=True`` 只做规划与冲突检测（不移动文件、不删目录）。
        返回 ``Result[list[Path]]``：data 为已恢复（或预览计划恢复）的目标路径；
        ``metrics.bytes_processed`` 为涉及字节数，``metrics.request_count`` 为
        涉及批次目录数。同名冲突（源目录已有同名文件 / 多批次同名）返回失败且
        不修改任何文件。
        """
        self._check_initialized()
        start_time = time.time()

        try:
            if not input_dir.exists():
                return Result.fail(error=f"输入目录不存在: {input_dir}", error_code=ErrorCodes.DIR_NOT_FOUND.value)

            moves = self._dissolver.plan(input_dir)
            if not moves:
                return Result.fail(
                    error=f"未找到可解散的批次目录 (batches/batch_*)：{input_dir}",
                    error_code=ErrorCodes.NO_FILES.value,
                )

            total_size = sum(src.stat().st_size for src, _dest in moves)
            batch_dir_count = len({src.parent for src, _dest in moves})

            if dry_run:
                restored = [dest for _src, dest in moves]
            else:
                restored, _removed = self._dissolver.dissolve(input_dir, moves=moves)

            metrics = ExecutionMetrics(
                duration=time.time() - start_time,
                bytes_processed=total_size,
                request_count=batch_dir_count,
            )
            return Result.ok(restored, metrics)

        except BatchConflictError as e:
            logger.warning(f"解散批次检测到冲突: {e}")
            return Result.fail(error=str(e), error_code=ErrorCodes.BATCH_FAILED.value)
        except Exception as e:
            logger.error(f"解散批次失败: {e}")
            return Result.fail(error=str(e), error_code=ErrorCodes.BATCH_FAILED.value)

    async def group_by_volume(self, input_dir: Path, output_dir: Path) -> Result[list[Path]]:
        """按卷目录打包 ZIP 归档"""
        self._check_initialized()
        start_time = time.time()

        try:
            if not input_dir.exists():
                return Result.fail(error=f"输入目录不存在: {input_dir}", error_code=ErrorCodes.DIR_NOT_FOUND.value)

            if not self.is_volume_structure(input_dir):
                return Result.fail(
                    error="未检测到卷-章结构，请使用普通批次归档", error_code=ErrorCodes.NOT_VOLUME_STRUCTURE.value
                )

            output_dir.mkdir(parents=True, exist_ok=True)

            created_archives, total_bytes = await self._volume_detector.group_by_volume(input_dir, output_dir)

            metrics = ExecutionMetrics(
                duration=time.time() - start_time,
                bytes_processed=total_bytes,
                request_count=len(created_archives),
            )

            return Result.ok(created_archives, metrics)

        except Exception as e:
            logger.error(f"按卷归档失败: {e}")
            return Result.fail(error=str(e), error_code=ErrorCodes.GROUP_BY_VOLUME_FAILED.value)
