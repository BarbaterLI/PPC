"""TTS 断点续传检查点管理器

保存和恢复任务状态，支持中断后继续执行
"""

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def make_task_id(input_file: Path | str, voice: str) -> str:
    """生成任务规范 ID（输入文件绝对路径 + 语音）。

    触发条件：检查点重建（``ppc resume``）与批量入队各自实现 ID 方案
    （前者用文件名 stem、后者用 md5）时，同一文件会以两个 ID 注册为两个
    任务、却指向同一输出路径与同一 ``.cache/{stem}`` 目录。后果：两个
    worker 并发合成同一文件，重复网络请求且写入相互竞争。

    因此两条路径必须调用同一函数，ID 仅由（绝对输入路径, 语音）决定。
    """
    # 用 abspath 而非 Path.resolve()：后者每个文件一次
    # GetFinalPathNameByHandle syscall（Windows 上 0.36–1.7 ms/次，采集阶段
    # 占比 48–73%，2000 章预启动多花 0.7–4.6 s）。abspath 已归一 `.`/`..`/
    # 分隔符且不做大小写折叠，与既有 resolve 结果保持一致（同一路径 0.01ms）。
    canonical = os.path.abspath(str(input_file))
    return hashlib.md5(f"{canonical}{voice}".encode()).hexdigest()[:16]


def _is_within(path: Path, root: Path) -> bool:
    """判断 ``path`` 解析后是否位于 ``root`` 之内（拒绝符号链接逃逸）。"""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _checkpoint_paths_within(data: "CheckpointData") -> bool:
    """校验检查点内所有任务文件路径均位于声明的 input/output 目录内。

    由 :meth:`CheckpointManager.load` 调用；文件系统/构建语义上任务文件
    必然在各自根目录之下，越界说明检查点被篡改（任意文件读写风险）。
    """
    in_root = Path(data.input_dir)
    out_root = Path(data.output_dir)
    for task in data.tasks.values():
        if not _is_within(Path(task.input_file), in_root):
            return False
        if not _is_within(Path(task.output_file), out_root):
            return False
    return True


class TaskStatus(str, Enum):
    """任务状态"""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    QUARANTINED = "quarantined"


@dataclass
class CheckpointTask:
    """检查点任务"""

    task_id: str
    input_file: str
    output_file: str
    voice: str
    text_len: int
    status: str
    attempts: int
    error: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0
    no_audio_retries: int = 0


@dataclass
class CheckpointData:
    """检查点数据"""

    checkpoint_id: str
    created_at: str
    updated_at: str
    input_dir: str
    output_dir: str
    voice: str
    total_tasks: int
    completed_tasks: int
    failed_tasks: int
    pending_tasks: int
    tasks: dict[str, CheckpointTask] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class CheckpointManager:
    """检查点管理器"""

    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = checkpoint_path
        self._data: CheckpointData | None = None

    def _count_status(self, tasks: dict[str, Any]) -> dict[str, int]:
        """统计任务状态计数（completed/failed/pending）。

        ``TaskStatus(str, Enum)`` 使得 ``TaskStatus.COMPLETED == "completed"`` 为真，
        因此无需再额外与字符串字面量比较。
        """
        counts = {"completed": 0, "failed": 0, "pending": 0}
        for task in tasks.values():
            task_status = task.status
            if task_status == TaskStatus.COMPLETED:
                counts["completed"] += 1
            elif task_status in (TaskStatus.FAILED, TaskStatus.QUARANTINED):
                counts["failed"] += 1
            else:
                counts["pending"] += 1
        return counts

    def _build_checkpoint_task(self, task_id: str, task: Any) -> CheckpointTask:
        """从任务对象构建 CheckpointTask。"""
        return CheckpointTask(
            task_id=task_id,
            input_file=str(task.input_file),
            output_file=str(task.output_file),
            voice=task.voice,
            text_len=task.text_len,
            status=task.status,
            attempts=task.attempts,
            error=task.error,
            created_at=task.created_at,
            updated_at=time.time(),
            no_audio_retries=getattr(task, "no_audio_retries", 0),
        )

    def create_checkpoint(self, input_dir: Path, output_dir: Path, voice: str, tasks: dict[str, Any]) -> CheckpointData:
        """创建检查点

        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            voice: 语音模型
            tasks: 任务字典 {task_id: TTSTask}
        """
        now = datetime.now().isoformat()
        checkpoint_id = f"checkpoint_{int(time.time())}"

        task_data = {task_id: self._build_checkpoint_task(task_id, task) for task_id, task in tasks.items()}

        # 保留既有检查点中的已完成条目。
        # 触发条件：resume 运行时 ``_resume_from_checkpoint`` 会跳过 completed
        # 任务、不把它们放进 ``_tasks``，此处若只按 ``_tasks`` 全量重建，
        # 已完成项会被抹除。后果：total/摘要少计已完成文件，进度回退。
        # 去重按输出文件（同一任务的身份），状态优先级：completed 不被
        # 本次的 pending/running 覆盖。
        if self._data is not None:
            covered_outputs = {task.output_file for task in task_data.values()}
            for existing_id, existing in self._data.tasks.items():
                if existing.status != TaskStatus.COMPLETED:
                    continue
                matches = [
                    tid for tid, task in task_data.items() if task.output_file == existing.output_file
                ]
                if matches:
                    for tid in matches:
                        if task_data[tid].status != TaskStatus.COMPLETED:
                            task_data[tid] = replace(existing, task_id=tid)
                elif existing.output_file not in covered_outputs:
                    # 本次 _tasks 中完全没有该文件（resume 跳过的已完成项）：
                    # 原样保留，保证 total/摘要计数不丢失。
                    task_data[existing_id] = replace(existing, task_id=existing_id)
                    covered_outputs.add(existing.output_file)

        counts = self._count_status(task_data)

        self._data = CheckpointData(
            checkpoint_id=checkpoint_id,
            created_at=now,
            updated_at=now,
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            voice=voice,
            total_tasks=len(task_data),
            completed_tasks=counts["completed"],
            failed_tasks=counts["failed"],
            pending_tasks=counts["pending"],
            tasks=task_data,
        )

        return self._data

    def update_checkpoint(self, tasks: dict[str, Any]) -> CheckpointData:
        """更新检查点

        Args:
            tasks: 更新后的任务字典
        """
        if self._data is None:
            raise RuntimeError("检查点尚未创建，请先调用 create_checkpoint()")

        for task_id, task in tasks.items():
            if task_id in self._data.tasks:
                checkpoint_task = self._data.tasks[task_id]
                checkpoint_task.status = task.status
                checkpoint_task.attempts = task.attempts
                checkpoint_task.error = task.error
                checkpoint_task.updated_at = time.time()
                checkpoint_task.no_audio_retries = getattr(task, "no_audio_retries", 0)
            else:
                self._data.tasks[task_id] = self._build_checkpoint_task(task_id, task)

        # 计数必须基于合并后的完整任务表（含 create_checkpoint 保留的
        # 已完成条目），否则每次 update 都会把已完成计数重置为 0——这正是
        # resume 后摘要少计已完成文件的原因。
        counts = self._count_status(self._data.tasks)
        self._data.completed_tasks = counts["completed"]
        self._data.failed_tasks = counts["failed"]
        self._data.pending_tasks = counts["pending"]
        self._data.total_tasks = len(self._data.tasks)
        self._data.updated_at = datetime.now().isoformat()

        return self._data

    def build_payload(self) -> dict[str, Any] | None:
        """构造可序列化的检查点快照字典（无数据时返回 None）。

        在事件循环线程内调用以固定快照（避免后台写盘期间任务表并发变化），
        实际 JSON 序列化与落盘交给 :meth:`save_payload` 在线程池执行。
        """
        if self._data is None:
            return None
        return {
            "checkpoint_id": self._data.checkpoint_id,
            "created_at": self._data.created_at,
            "updated_at": self._data.updated_at,
            "input_dir": self._data.input_dir,
            "output_dir": self._data.output_dir,
            "voice": self._data.voice,
            "total_tasks": self._data.total_tasks,
            "completed_tasks": self._data.completed_tasks,
            "failed_tasks": self._data.failed_tasks,
            "pending_tasks": self._data.pending_tasks,
            "tasks": {
                task_id: {
                    "task_id": task.task_id,
                    "input_file": task.input_file,
                    "output_file": task.output_file,
                    "voice": task.voice,
                    "text_len": task.text_len,
                    "status": task.status,
                    "attempts": task.attempts,
                    "error": task.error,
                    "created_at": task.created_at,
                    "updated_at": task.updated_at,
                    "no_audio_retries": task.no_audio_retries,
                }
                for task_id, task in self._data.tasks.items()
            },
            "metadata": self._data.metadata,
        }

    def save_payload(self, payload: dict[str, Any]) -> bool:
        """把 :meth:`build_payload` 的快照紧凑写入文件（可在后台线程执行）。"""
        try:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            # Write to temp file first, then atomically rename。
            # 紧凑 JSON（无 indent）：N=2000 时体积 765 KB → ~380 KB，写入更快。
            temp_path = self.checkpoint_path.with_suffix(".tmp")
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
            import os

            os.replace(str(temp_path), str(self.checkpoint_path))
            logger.debug("检查点已保存: %s", self.checkpoint_path)
            return True
        except Exception as e:
            logger.error(f"保存检查点失败: {e}")
            try:
                temp_path = self.checkpoint_path.with_suffix(".tmp")
                if temp_path.exists():
                    temp_path.unlink()
            except Exception:
                pass
            return False

    def save(self) -> bool:
        """保存检查点到文件

        Returns:
            是否保存成功
        """
        if self._data is None:
            logger.warning("没有检查点数据可保存")
            return False
        payload = self.build_payload()
        if payload is None:
            return False
        return self.save_payload(payload)

    def load(self) -> CheckpointData | None:
        """从文件加载检查点

        Returns:
            检查点数据，如果文件不存在或格式错误则返回 None
        """
        if not self.checkpoint_path.exists():
            return None

        try:
            with open(self.checkpoint_path, encoding="utf-8") as f:
                data_dict = json.load(f)

            tasks = {}
            for task_id, task_data in data_dict.get("tasks", {}).items():
                tasks[task_id] = CheckpointTask(
                    task_id=task_data["task_id"],
                    input_file=task_data["input_file"],
                    output_file=task_data["output_file"],
                    voice=task_data["voice"],
                    text_len=task_data["text_len"],
                    status=task_data["status"],
                    attempts=task_data["attempts"],
                    error=task_data.get("error"),
                    created_at=task_data.get("created_at", 0.0),
                    updated_at=task_data.get("updated_at", 0.0),
                    no_audio_retries=task_data.get("no_audio_retries", 0),
                )

            self._data = CheckpointData(
                checkpoint_id=data_dict["checkpoint_id"],
                created_at=data_dict["created_at"],
                updated_at=data_dict["updated_at"],
                input_dir=data_dict["input_dir"],
                output_dir=data_dict["output_dir"],
                voice=data_dict["voice"],
                total_tasks=data_dict["total_tasks"],
                completed_tasks=data_dict["completed_tasks"],
                failed_tasks=data_dict["failed_tasks"],
                pending_tasks=data_dict["pending_tasks"],
                tasks=tasks,
                metadata=data_dict.get("metadata", {}),
            )

            # 容错加固：拒绝路径越界的检查点。任务文件按构造必然位于
            # input_dir/output_dir 之内；被篡改的 JSON 令 resume 阶段读写
            # 任意路径时会在此被拦截（CWE-22 任意文件读写缓解）。
            if not _checkpoint_paths_within(self._data):
                logger.error(f"检查点路径越界，拒绝加载: {self.checkpoint_path}")
                self._data = None
                return None

            logger.info(f"检查点已加载: {self.checkpoint_path}")
            return self._data

        except Exception as e:
            logger.error(f"加载检查点失败: {e}")
            return None

    def rebuild_from_cache(
        self,
        input_dir: Path,
        output_dir: Path,
        voice: str,
        cache_root: Path | None = None,
    ) -> CheckpointData | None:
        """根据已存在的 .cache 分段和 input/output 文件重建检查点。

        扫描 cache_root 下所有子目录，把对应 input 文件已存在 cache 但 output
        文件尚未生成（或不完整）的任务标记为 pending；output 已存在且非空的
        任务标记为 completed。

        Args:
            input_dir: 输入目录（含 .txt 文件）
            output_dir: 输出目录（含 .cache 子目录）
            voice: 语音模型
            cache_root: cache 根目录，默认 output_dir / ".cache"

        Returns:
            重建后的 CheckpointData，若没有任何可恢复任务则返回 None
        """
        from src.utils.files import quick_probe
        cache_root = cache_root or (output_dir / ".cache")
        if not cache_root.exists():
            logger.warning("未找到 cache 目录: %s", cache_root)
            return None

        tasks: dict[str, CheckpointTask] = {}
        completed = 0
        pending = 0
        now = time.time()

        for cache_subdir in sorted(cache_root.iterdir()):
            if not cache_subdir.is_dir():
                continue

            stem = cache_subdir.name
            input_file = input_dir / (stem + ".txt")
            if not input_file.exists():
                logger.debug("跳过无对应 input 的 cache: %s", cache_subdir)
                continue

            output_file = output_dir / (stem + ".mp3")
            # 与 TTSExecutor._collect_input_tasks 使用同一 ID 方案：若这里
            # 用 stem，resume 重建的检查点任务无法与 convert --resume 的
            # 扫描结果去重，同一文件会被注册两次并并发写同一输出。
            task_id = make_task_id(input_file, voice)

            # output 已存在且非空 -> 视为已完成
            if output_file.exists() and output_file.stat().st_size > 0:
                status = TaskStatus.COMPLETED
                completed += 1
            # cache 目录中存在任何段文件 -> 视为待处理，让 convert --resume 继续补全/合并
            elif any(cache_subdir.glob("*_seg_*.mp3")):
                status = TaskStatus.PENDING
                pending += 1
            else:
                continue

            tasks[task_id] = CheckpointTask(
                task_id=task_id,
                input_file=str(input_file),
                output_file=str(output_file),
                voice=voice,
                # 缓存重建为一次性扫描：text_len 用字节大小探测即可（执行阶段
                # 超时启发式仍按实际解码字符数计算，不受此近似影响）
                text_len=quick_probe(input_file)[1],
                status=status,
                attempts=0,
                error=None,
                created_at=now,
                updated_at=now,
                no_audio_retries=0,
            )

        if not tasks:
            logger.warning("未从 cache 中重建出任何任务")
            return None

        now_iso = datetime.now().isoformat()
        self._data = CheckpointData(
            checkpoint_id=f"rebuilt_checkpoint_{int(now)}",
            created_at=now_iso,
            updated_at=now_iso,
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            voice=voice,
            total_tasks=len(tasks),
            completed_tasks=completed,
            failed_tasks=0,
            pending_tasks=pending,
            tasks=tasks,
            metadata={"rebuilt_from_cache": str(cache_root)},
        )

        return self._data

    def get_pending_tasks(self) -> list[CheckpointTask]:
        """获取待处理任务（包括失败和隔离的任务，不包括运行中的）"""
        if self._data is None:
            return []

        return [task for task in self._data.tasks.values() if task.status in ("pending", "failed", "quarantined")]

    def get_completed_tasks(self) -> list[CheckpointTask]:
        """获取已完成任务"""
        if self._data is None:
            return []

        return [task for task in self._data.tasks.values() if task.status == "completed"]

    def get_failed_tasks(self) -> list[CheckpointTask]:
        """获取失败任务"""
        if self._data is None:
            return []

        return [task for task in self._data.tasks.values() if task.status in ("failed", "quarantined")]

    def delete(self) -> bool:
        """删除检查点文件"""
        try:
            if self.checkpoint_path.exists():
                self.checkpoint_path.unlink()
                logger.info(f"检查点已删除: {self.checkpoint_path}")
                return True
            return False
        except Exception as e:
            logger.error(f"删除检查点失败: {e}")
            return False

    def get_summary(self) -> dict[str, Any]:
        """获取检查点摘要"""
        if self._data is None:
            return {}

        return {
            "checkpoint_id": self._data.checkpoint_id,
            "created_at": self._data.created_at,
            "updated_at": self._data.updated_at,
            "input_dir": self._data.input_dir,
            "output_dir": self._data.output_dir,
            "voice": self._data.voice,
            "total_tasks": self._data.total_tasks,
            "completed_tasks": self._data.completed_tasks,
            "failed_tasks": self._data.failed_tasks,
            "pending_tasks": self._data.pending_tasks,
            "progress_percent": (
                self._data.completed_tasks / self._data.total_tasks * 100 if self._data.total_tasks > 0 else 0
            ),
            "checkpoint_file": str(self.checkpoint_path),
        }
