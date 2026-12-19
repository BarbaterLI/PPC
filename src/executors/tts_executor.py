"""TTS 执行器

核心 TTS 任务执行器，包含任务定义、并发控制和执行逻辑。
批量任务的工作协程编排由 :class:`WorkerPool` 承担，任务重试/失败/检查点
处理为本类的私有方法（原 ``tts_segment`` 模块级函数已全部并入，
消除了"外部函数读写执行器私有属性"的伪封装）。
"""

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import PPCConfig
from ..core.exceptions import ErrorCodes, ExecutorError
from ..reliability import (
    BatchResult,
    CircuitBreakerError,
    ExecutionMetrics,
    ExecutionResult,
    RetryPolicy,
    TaskResult,
)
from ..utils.files import read_text_auto
from .base import BaseExecutor
from .checkpoint import CheckpointManager, make_task_id
from .quarantine import QuarantineQueue
from .tts_worker_pool import RampUpController, WorkerPool

logger = logging.getLogger(__name__)


@dataclass
class TTSTask:
    """TTS 任务"""

    id: str
    input_file: Path
    output_file: Path
    voice: str = ""
    text_len: int = 0
    status: str = "pending"
    priority: int = 0
    attempts: int = 0
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    no_audio_retries: int = 0


#: 命中这些片段说明「再试也不会成功」：额度/余额用尽、鉴权失败、模型或参数非法。
#: 刻意不匹配裸的 ``401``/``402``——错误文本里出现数字不等于状态码，
#: 误判成「永久失败」比多试两次代价更大。
_FATAL_ERROR_MARKERS = (
    "insufficient_quota",
    "quota exceeded",
    "exceeded your current quota",
    "余额不足",
    "额度不足",
    "额度已用尽",
    "invalid api key",
    "incorrect api key",
    "unauthorized",
    "model not found",
    "does not exist",
)


def _fatal_error_from_message(message: str | None) -> Exception | None:
    """把引擎的失败字符串映射为不可重试异常（无法判定时返回 None）。

    为什么需要：引擎把 ``QuotaError`` / ``PermanentError`` 统一压成
    ``result.error`` 字符串，executor 拿不到异常对象。若不看内容，额度用尽后
    每个任务仍会重试 3 次（20 章 × 4 次 = 80 次无效请求）。
    """
    if not message:
        return None
    low = message.lower()
    if any(marker in low for marker in _FATAL_ERROR_MARKERS):
        from src.core.exceptions import PermanentError

        return PermanentError(message)
    return None


def _is_no_audio_error(result: ExecutionResult) -> bool:
    return bool(
        result.error_code == ErrorCodes.TTS_NO_AUDIO_RECEIVED.value
        or (result.error and "no audio was received" in result.error.lower())
    )


class TTSExecutor(BaseExecutor[Path, Any]):
    """TTS 执行器

    管理文本到语音的批量转换任务，支持:
    - 并发任务调度
    - 断点续传
    - 失败隔离
    - 并发渐进预热
    """

    def __init__(
        self,
        config: PPCConfig | None = None,
        retry_policy: RetryPolicy | None = None,
        *,
        tts_backend: str | None = None,
        tts_proxy: str | None = None,
    ):
        super().__init__(config, retry_policy)
        self._tasks: dict[str, TTSTask] = {}
        self._worker_pool: WorkerPool | None = None
        self._is_running = False
        self._input_dir: Path | None = None
        self._output_dir: Path | None = None
        self._voice: str | None = None
        self.total_retries = 0
        # CLI 透传：覆盖 config.tts.anti_risk_control.backend / proxy（优先级 CLI > config > default）
        self._tts_backend: str | None = tts_backend
        self._tts_proxy: str | None = tts_proxy

        # 配置了 tts.backend_plugin 时是否已完成「按需加载扩展以注册后端」的尝试
        self._backend_ensured: bool = False
        # AUDIO_CONVERTER 扩展是否已完成注册尝试（幂等标记，见 _ensure_audio_converters）
        self._converters_ensured: bool = False
        # 为注册后端而创建的扩展加载器（持有引用以便 cleanup() 时释放扩展）
        self._backend_loader: Any = None

        self._checkpoint_manager: CheckpointManager | None = None
        self._checkpoint_interval = 5
        self._tasks_since_checkpoint = 0
        self._checkpoint_saving = False

        self._quarantine_queue: QuarantineQueue | None = None

        self._ramp_up_controller: RampUpController | None = None
        self._disable_timeout: bool = False

        # Shared UAHealthFilter — created once per executor so that
        # NoAudioReceived counts accumulate across executor-level silent
        # retries. Without this, per-UA counts reset on every retry and
        # the UA switch verification threshold can never be reached.
        self._shared_ua_health_filter: Any | None = None

        # 音频转换后处理器列表（默认空，便于测试注入；未注册时行为完全不变）
        self._audio_converters: list = []

        # 单遍 IO 文本复用缓存（12.x W2-B）：入队阶段已全量解码出的文本，
        # execute() 直接复用，省掉执行阶段的第二次全读。容量与并发数挂钩
        # （initialize 内设定），逐出最旧条目——最坏情况也只是回退磁盘重读，
        # 语义不变。
        self._text_cache: OrderedDict[str, str] = OrderedDict()
        self._text_cache_bytes = 0
        # 64MB 解码文本上界（≈6400 万字节的章节缓冲），逐出最旧防止无界增长
        self._text_cache_cap_bytes = 64 * 1024 * 1024

        anti_risk = self.config.tts.anti_risk_control
        if anti_risk.enabled and anti_risk.user_agents:
            from src.engines.ua_health_filter import UAHealthFilter
            self._shared_ua_health_filter = UAHealthFilter(
                cooldown_seconds=anti_risk.ua_health_cooldown_seconds,
                no_audio_threshold=anti_risk.ua_no_audio_threshold,
            )

        # Shared TTSEngine — created once in initialize() and reused for
        # all tasks to avoid leaking TCPConnector / aiohttp sessions.
        # Previously execute() created a fresh engine per call, causing
        # "Session is closed" errors under batch processing.
        self._engine: Any | None = None

    async def _ensure_configured_backend(self) -> None:
        """确保配置的 ``tts.backend_plugin`` 已在后端注册表中可用。

        背景：扩展默认**仅在 ``ppc ext ...`` 调用时加载**（避免为普通命令引入
        不必要的启动开销与安全扫描），而 ``ppc.tts.v1`` 的扩展后端是在扩展
        加载时由加载器注册进 ``backend_registry`` 的。若不在解析前补齐，
        ``EdgeTTSHttpClient._resolve_tts_backend`` 会因注册表缺失该后端而
        **静默回退内置 edge_tts**（离线环境下表现为长时间无进展直至超时）。

        仅在配置了 ``tts.backend_plugin`` 时执行，未配置时零开销；是幂等的，
        多次 ``initialize()`` 只尝试一次。

        依赖方向：executors 位于 engines 之上，此处对扩展加载器做**函数体内
        延迟导入**，不引入模块级依赖，也不触碰 engines ↛ extensions 的单向约束。
        """
        backend_name = str(getattr(self.config.tts, "backend_plugin", "") or "").strip()
        if not backend_name or self._backend_ensured:
            return

        from ..engines.tts_protocol import backend_registry, ensure_builtin_backends

        ensure_builtin_backends()
        if backend_registry.get(backend_name) is not None:
            # 内置后端，或先前已由扩展加载器注册：结论已确定，无需再试。
            self._backend_ensured = True
            return

        try:
            from ..extensions.loader import (
                ExtensionLoader,
                build_loader_from_config,
                extension_auto_load_by_config,
            )

            if not extension_auto_load_by_config():
                logger.warning(
                    "配置的 TTS 后端 %r 需要加载扩展，但 extensions.auto_load=false，已跳过加载",
                    backend_name,
                )
                self._backend_ensured = True  # 配置层面已明确拒绝，重试无意义
                return
            loader = build_loader_from_config() or ExtensionLoader()
            # 持有 loader 引用：它是扩展实例的宿主，若在此处被 GC 回收，
            # 扩展的 cleanup() 将永远不会被调用（executable 扩展的进程/IPC/
            # 监控线程随之泄漏）。cleanup() 中统一释放。
            # 只需 TTS_BACKEND 类型：按需加载，避免为解析后端 import 全部扩展
            from ..extensions.base import ExtensionType

            await loader.load_all_extensions(types={ExtensionType.TTS_BACKEND})
            self._backend_loader = loader
        except Exception as exc:  # noqa: BLE001 - 加载失败不应阻断转换流程
            # 注意：不在失败时置位 _backend_ensured —— 这是**瞬时**失败
            # （导入错误、磁盘抖动等），下次 initialize() 应允许重试；
            # 否则一次偶发失败会让该后端在整个进程生命周期内永久不可用。
            logger.warning("为解析 TTS 后端 %r 而加载扩展失败: %s", backend_name, exc)
            return

        if backend_registry.resolve(backend_name) is None:
            logger.warning(
                "配置的 TTS 后端 %r 不可用（扩展未安装/未启用/未通过协议协商），"
                "本次将回退内置 edge_tts。可用 'ppc ext list' 检查扩展状态。",
                backend_name,
            )
        self._backend_ensured = True

    async def _ensure_audio_converters(self) -> None:
        """把 AUDIO_CONVERTER 类型的扩展注册进本执行器（幂等）。

        背景：``register_audio_converter()`` 与 ``_apply_audio_converters()``
        早已实现，但生产路径从未调用注册，导致声明为 ``audio_converter`` 的
        扩展加载成功后永远不生效。本方法补齐这条接线。

        依赖方向：与 ``_ensure_configured_backend`` 同理——函数体内延迟导入，
        不引入模块级依赖，不触碰 engines ↛ extensions 的单向约束。

        无此类扩展时零开销：``aget_active_extensions`` 返回空列表即直接返回，
        不触发扩展加载以外的动作。
        """
        if self._converters_ensured:
            return
        self._converters_ensured = True
        try:
            from ..extensions.active import aget_active_extensions, get_extension_type

            ext_type = get_extension_type("audio_converter")
            if ext_type is None:
                return
            converters = await aget_active_extensions(ext_type)
        except Exception as exc:  # noqa: BLE001 - 扩展问题不阻断转换
            logger.warning("加载 AUDIO_CONVERTER 扩展失败: %s", exc)
            return

        for converter in converters:
            try:
                if not converter.is_available():
                    logger.info("音频转换器 %s 不可用，已跳过", converter.get_name())
                    continue
            except Exception as exc:  # noqa: BLE001
                logger.warning("音频转换器可用性检查失败，已跳过: %s", exc)
                continue
            self.register_audio_converter(converter)
            logger.info("已注册音频转换器扩展: %s", converter.get_name())

    async def initialize(self):
        self._cancel_requested = False
        self._initialized = True
        self._is_running = False
        self._tasks = {}
        self._text_cache.clear()
        self._text_cache_bytes = 0
        self.total_retries = 0
        self._tasks_since_checkpoint = 0

        # 后端插件可能在扩展中，需在构造 TTSEngine（其构造期即解析后端名）
        # 之前补齐注册，否则配置的后端永远不会被命中。
        await self._ensure_configured_backend()

        # AUDIO_CONVERTER 扩展接线：此前 register_audio_converter() 只有测试在调，
        # 生产路径从不注册，导致该类型扩展加载成功却永不生效（静默失败）。
        await self._ensure_audio_converters()

        concurrency = self.config.tts.concurrency
        if self.config.tts.ramp_up_enabled:
            # Ramp-up: start with 1, gradually release to target concurrency
            self._ramp_up_controller = RampUpController(
                target_concurrency=concurrency,
                duration=self.config.tts.ramp_up_duration,
            )
        else:
            self._ramp_up_controller = None

        self._worker_pool = WorkerPool(
            concurrency=concurrency,
            processor=self._execute_task_with_retry,
            ramp_up_controller=self._ramp_up_controller,
        )

        quarantine_delay = getattr(self.config.tts, "quarantine_delay", 300.0)
        self._quarantine_queue = QuarantineQueue(delay=quarantine_delay)

        # Create the shared TTSEngine once and reuse it for all tasks.
        # If a previous engine exists (re-initialization), clean it up first.
        if self._engine is not None:
            try:
                await self._engine.cleanup()
            except Exception as e:  # noqa: BLE001
                logger.warning("清理旧 TTS 引擎失败 / Failed to cleanup previous engine: %s", e)
            self._engine = None

        from ..engines.tts_engine import TTSEngine

        self._engine = TTSEngine(
            self.config,
            backend_override=self._tts_backend,
            proxy_override=self._tts_proxy,
            ua_health_filter=self._shared_ua_health_filter,
        )

        logger.info(
            "TTS执行器初始化完成: voice=%s, concurrency=%d",
            self.config.tts.voice,
            concurrency,
        )

    async def cleanup(self):
        self._is_running = False
        self._initialized = False
        self._tasks.clear()
        self._text_cache.clear()
        self._text_cache_bytes = 0
        if self._worker_pool is not None:
            self._worker_pool.clear_workers()

        if self._engine is not None:
            try:
                await self._engine.cleanup()
            except Exception as e:  # noqa: BLE001
                logger.warning("清理 TTS 引擎失败 / Failed to cleanup engine: %s", e)
            self._engine = None

        # 释放为注册后端而加载的扩展：调用其 cleanup()（停 executable 进程、
        # 关 IPC、反注册后端），避免进程被回收前扩展资源一直悬空。
        if self._backend_loader is not None:
            try:
                await self._backend_loader.clear()
            except Exception as e:  # noqa: BLE001
                logger.warning("清理扩展后端失败 / Failed to clear backend extensions: %s", e)
            finally:
                self._backend_loader = None
                self._backend_ensured = False  # 允许下次 initialize 重新加载

    def _remember_text(self, key: str, text: str) -> None:
        """入队阶段缓存已解码文本供 execute 复用；按总字节封顶逐出最旧。

        音频章节通常数十 KB，一个批次全缓存也远小于 ``_text_cache_bytes``，
        故正常批次 execute 命中率≈100%（每文件仅一次全量读）。仅当累计体积
        超上限（病态超大文件/超长批次）才逐出，最坏回退到磁盘重读，语义不变。
        """
        self._text_cache[key] = text
        self._text_cache.move_to_end(key)
        self._text_cache_bytes += len(text)
        while self._text_cache_bytes > self._text_cache_cap_bytes and len(self._text_cache) > 1:
            _k, evicted = self._text_cache.popitem(last=False)
            self._text_cache_bytes -= len(evicted)

    def _take_text(self, key: str) -> str | None:
        """取出（并移除）预读文本；未命中返回 None。"""
        text = self._text_cache.pop(key, None)
        if text is not None:
            self._text_cache_bytes -= len(text)
        return text

    async def execute(
        self,
        input_path: Path,
        output_path: Path,
        disable_timeout: bool = False,
        progress_handler: Any | None = None,
        text: str | None = None,
        segments: list[str] | None = None,
    ) -> ExecutionResult:
        """执行单个 TTS 任务：读取文本文件并调用引擎合成语音

        ``text`` 显式传入，或命中入队阶段的预读缓存时，跳过磁盘全读
        （单遍 IO 快路径）；否则用 :func:`read_text_auto` 一次探测+读取。
        """
        self._check_initialized()
        self._disable_timeout = disable_timeout
        start_time = time.time()
        try:
            if not input_path.exists():
                return ExecutionResult.fail(
                    error=f"输入文件不存在: {input_path}",
                    error_code="FILE_NOT_FOUND",
                )

            if text is None:
                text = self._take_text(str(input_path))
            if text is None:
                text, _encoding = await asyncio.to_thread(read_text_auto, input_path)

            if not text or not text.strip():
                return ExecutionResult.fail(
                    error="文本内容为空",
                    error_code="EMPTY_CONTENT",
                )

            if self._engine is None:
                raise RuntimeError("TTSExecutor 未初始化，请先调用 initialize()")

            if segments is not None:
                result = await self._engine.synthesize_segmented(
                    text,
                    output_path,
                    disable_timeout=disable_timeout,
                    progress_handler=progress_handler,
                    segments=segments,
                )
            else:
                result = await self._engine.synthesize_segmented(
                    text,
                    output_path,
                    disable_timeout=disable_timeout,
                    progress_handler=progress_handler,
                )

            if not result.success:
                return result

            # 合成成功后按序执行音频转换后处理，用返回值作为最终输出路径
            output_path = self._apply_audio_converters(output_path)

            metrics = ExecutionMetrics(
                duration=time.time() - start_time,
                bytes_processed=output_path.stat().st_size if output_path.exists() else 0,
            )
            return ExecutionResult.ok(output_path, metrics)

        except Exception as e:
            logger.error("TTS执行失败: %s", e)
            return ExecutionResult.fail(
                error=str(e),
                error_code="TTS_EXECUTION_FAILED",
            )
        finally:
            self._disable_timeout = False

    def register_audio_converter(self, converter) -> None:
        """注册音频转换器扩展（转换后处理）。

        单个 TTS 小任务合成成功后，将按注册顺序调用这些转换器
        对输出音频做后处理。
        """
        self._audio_converters.append(converter)

    def _apply_audio_converters(self, output_path: Path) -> Path:
        """按序对输出音频执行已注册的音频转换后处理。

        - 仅对 ``is_available()`` 为 True 的转换器调用 ``convert``
        - 单个转换器抛异常时记录 warning 并继续，不中断主流程
        - 无转换器时直接返回原 ``output_path``

        返回:
            最终输出路径（可能被某个转换器的返回路径替换）。
        """
        if not self._audio_converters:
            return output_path

        current_path = output_path
        for converter in self._audio_converters:
            try:
                if not converter.is_available():
                    continue
                # duck-typing，不做 isinstance 以规避循环依赖
                result = converter.convert(
                    input_path=current_path,
                    output_path=current_path,
                    options={},
                )
                if result is not None:
                    current_path = result
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "音频转换器 %s 处理失败，跳过: %s",
                    getattr(converter, "get_name", lambda: "unknown")(),
                    e,
                )
        return current_path

    async def execute_one(
        self,
        input_path: Path,
        output_path: Path,
        progress_handler: Any | None = None,
        text: str | None = None,
        segments: list[str] | None = None,
    ) -> bool:
        """--one 模式：单文件无限重试，单次无超时。

        - 失败后固定退避 N 秒（默认复用 no_audio.delay_seconds）后继续
        - Ctrl+C 立即抛出 KeyboardInterrupt
        - ``text``：调用方已预读的文本（如 CLI 预分段计数），首次尝试直接复用
        - ``segments``：调用方已切好的分段列表（仅首次尝试复用，避免重复分段）
        """
        self._check_initialized()
        attempt = 0
        # 任务只注册一次；每次尝试仅推进 start/retry/complete 回调
        task_id = "one"
        if progress_handler:
            progress_handler.register_task(task_id, input_path.name)
        try:
            while True:
                attempt += 1
                if progress_handler:
                    progress_handler.on_task_start(task_id)

                result = await self.execute(
                    input_path,
                    output_path,
                    disable_timeout=True,
                    progress_handler=progress_handler,
                    text=text,
                    segments=segments,
                )
                text = None  # 重试时重读文件，反映磁盘最新内容
                segments = None
                if result.success:
                    if progress_handler:
                        progress_handler.on_task_complete(task_id, True)
                    return True

                err = (result.error or "未知错误")[:120]
                delay = self.config.reliability.tts_no_audio.delay_seconds
                breaker_delay = self._breaker_recovery_delay()
                if breaker_delay > 0:
                    delay = max(delay, breaker_delay)
                logger.warning("[--one] 第 %d 次失败, %.1fs 后重试: %s", attempt, delay, err)
                if progress_handler:
                    progress_handler.on_retry(task_id, attempt, err, delay)
                if delay > 0:
                    await asyncio.sleep(delay)
        finally:
            self._disable_timeout = False

    def enable_checkpoint(self, checkpoint_path: Path):
        """启用断点续传"""
        self._checkpoint_manager = CheckpointManager(checkpoint_path)

    async def add_batch(
        self,
        input_dir: Path,
        output_dir: Path,
        voice: str | None = None,
        pattern: str = "*.txt",
        recursive: bool = False,
    ) -> BatchResult:
        """批量添加 TTS 任务（无进度回调）。

        ``recursive`` 透传给 :meth:`add_batch_with_progress`，与其行为一致；
        旧 monkey-patch 实现丢弃了 ``recursive``，此处修复该不一致。
        """
        return await self.add_batch_with_progress(
            input_dir, output_dir, progress_handler=None, voice=voice, pattern=pattern, recursive=recursive
        )

    def _require_pool(self) -> WorkerPool:
        """返回已初始化的 worker pool；未初始化时 fail-fast。

        触发条件：调用方跳过 ``initialize()`` 直接跑批（或 ``initialize``
        中途抛异常后仍继续）。
        后果（旧实现）：在 ``self._worker_pool.start(...)`` 处抛
        ``AttributeError: 'NoneType' object has no attribute 'start'``——
        错误信息与真实原因（未初始化）无关，排查时几乎无法定位。
        """
        if self._worker_pool is None:
            raise ExecutorError("TTS 执行器未初始化：请先 await initialize()")
        return self._worker_pool

    async def add_batch_with_progress(
        self,
        input_dir: Path,
        output_dir: Path,
        progress_handler: Any | None = None,
        voice: str | None = None,
        pattern: str = "*.txt",
        recursive: bool = False,
    ) -> BatchResult:
        """批量添加 TTS 任务并支持进度回调。"""
        self._check_initialized()
        start_time = time.time()

        if not input_dir.exists():
            return BatchResult(total=0, failed=1, duration=time.time() - start_time)

        voice = voice or self.config.tts.voice
        self._input_dir = input_dir
        self._output_dir = output_dir
        self._voice = voice

        await self._resume_from_checkpoint(progress_handler)
        # 恢复检查点后仍要重新扫描输入目录：除已恢复的任务外，
        # 也会发现中断后新加入的 .txt 文件（_collect_input_tasks 会跳过
        # 已在 _tasks 中的任务，不会重复注册检查点任务）。
        await self._collect_input_tasks(input_dir, output_dir, voice, pattern, recursive, progress_handler)

        total = len(self._tasks)
        if total == 0:
            return BatchResult(total=0, duration=time.time() - start_time)

        # 同步 progress_handler 的 total_tasks 与实际注册任务数
        # （断点续传时只注册 pending 任务，total 可能小于 convert.py 预扫描的数量）
        if progress_handler is not None:
            progress_handler.set_total_tasks(total)

        self._is_running = True
        pool = self._require_pool()
        await pool.start(progress_handler)
        await pool.wait_all()
        # 隔离任务到期后自动重试（此前隔离队列只写不读，重试从未发生）
        await self._drain_quarantine(progress_handler)
        await pool.shutdown()

        # 批次结束必须落一次最终检查点：_save_checkpoint_if_needed 仅每
        # checkpoint_interval(5) 个任务存一次，末尾不足 5 个的完成任务不会落盘。
        # 缺这次保存时，checkpoint 仍把它们记为 pending，resume 会（因
        # _resume_from_checkpoint 直接按 pending 入队、不查 output-exists）把
        # 已完成的最后 <5 个任务重新合成一遍，浪费网络与时间。
        await self._save_checkpoint()

        return self._build_batch_result(total, start_time)

    async def _drain_quarantine(self, progress_handler: Any | None, max_rounds: int = 8) -> None:
        """把已到期的隔离任务重新入队并重试。

        仅在 ``_quarantine_queue`` 已启用且存在到期任务时生效；`max_rounds`
        上限防止 delay=0 + 持续失败时无限循环。尚未到期的隔离任务不在这里
        阻塞等待（默认 delay=300s，原地等待会让批次结束挂起数分钟）：它们
        以 ``quarantined`` 状态保存在检查点中，下次运行由
        ``_resume_from_checkpoint`` 重新入队重试。
        """
        if self._quarantine_queue is None:
            return

        for _ in range(max_rounds):
            ready = self._quarantine_queue.get_ready_tasks()
            if not ready:
                remaining = len(self._quarantine_queue)
                if remaining:
                    logger.info("%d 个隔离任务尚未到期，将在下次运行从检查点恢复重试", remaining)
                return

            for q_task in ready:
                data = q_task.task_data
                task = TTSTask(
                    id=q_task.task_id,
                    input_file=Path(data["input_file"]),
                    output_file=Path(data["output_file"]),
                    voice=data.get("voice", self._voice or ""),
                    text_len=data.get("text_len", 0),
                    status="pending",
                    attempts=q_task.failure_count,
                )
                self._tasks[q_task.task_id] = task
                await self._require_pool().enqueue(task)
                if progress_handler:
                    progress_handler.register_task(q_task.task_id, Path(data["input_file"]).name)

            logger.info("重新入队 %d 个到期隔离任务，等待重试完成", len(ready))
            await self._require_pool().wait_all()

    async def _resume_from_checkpoint(self, progress_handler: Any | None) -> bool:
        """从检查点恢复任务到队列。返回是否发生了恢复。"""
        if self._checkpoint_manager is None:
            return False

        checkpoint_data = self._checkpoint_manager.load()
        if not checkpoint_data:
            return False

        logger.info("从检查点恢复: %s", checkpoint_data.checkpoint_id)
        logger.info(
            "已完成: %d, 失败: %d, 待处理: %d",
            checkpoint_data.completed_tasks,
            checkpoint_data.failed_tasks,
            checkpoint_data.pending_tasks,
        )

        restored = 0
        skipped_existing = 0
        for _stored_id, checkpoint_task in checkpoint_data.tasks.items():
            # 旧检查点可能以文件名 stem 作为 task_id（rebuild_from_cache 旧
            # 实现），新版统一为 make_task_id。此处一律换算成规范 ID：
            # 否则 completed 项虽被跳过、但 pending 项会与
            # _collect_input_tasks 计算出的新 ID 不匹配，同一文件被二次注册
            # 并并发写同一输出（重复网络请求 + 写入竞争）。
            task_id = make_task_id(
                checkpoint_task.input_file, checkpoint_task.voice or checkpoint_data.voice
            )

            if checkpoint_task.status == "completed":
                continue

            # failed/running/quarantined 都重置为 pending 以便重新处理
            # failed/quarantined: 保留 error 用于诊断；pending/running: 清空旧 error
            if checkpoint_task.status in ("pending", "running", "failed", "quarantined"):
                resume_status = "pending"
                resume_error = (
                    checkpoint_task.error
                    if checkpoint_task.status in ("failed", "quarantined")
                    else None
                )
            else:
                resume_status = checkpoint_task.status
                resume_error = checkpoint_task.error

            # 同一规范 ID 已恢复（旧检查点同时存在 stem 与 md5 两条记录）：
            # 只保留先到者，避免同一任务重复入队/并发合成。
            if task_id in self._tasks:
                skipped_existing += 1
                continue

            task = TTSTask(
                id=task_id,
                input_file=Path(checkpoint_task.input_file),
                output_file=Path(checkpoint_task.output_file),
                voice=checkpoint_task.voice,
                text_len=checkpoint_task.text_len,
                status=resume_status,
                attempts=checkpoint_task.attempts,
                error=resume_error,
                created_at=checkpoint_task.created_at,
                no_audio_retries=getattr(checkpoint_task, "no_audio_retries", 0),
            )
            self._tasks[task_id] = task
            restored += 1

            if task.status == "pending":
                await self._require_pool().enqueue(task)

                if progress_handler:
                    input_path = (
                        Path(task.input_file) if isinstance(task.input_file, (str, Path)) else task.input_file
                    )
                    progress_handler.register_task(task_id, input_path.name)

        logger.info(
            "从检查点恢复 %d 个待处理任务（检查点共 %d 个任务，已完成 %d 个，跳过已有 %d 个）",
            restored,
            checkpoint_data.total_tasks,
            checkpoint_data.completed_tasks,
            skipped_existing,
        )
        return True

    async def _collect_input_tasks(
        self,
        input_dir: Path,
        output_dir: Path,
        voice: str,
        pattern: str,
        recursive: bool,
        progress_handler: Any | None,
    ):
        """扫描输入目录，把匹配且未完成的文件注册为任务并入队。"""
        txt_files = sorted(input_dir.rglob(pattern)) if recursive else sorted(input_dir.glob(pattern))

        if not txt_files:
            logger.warning("未找到匹配文件：%s", pattern)
            return

        for txt_file in txt_files:
            if recursive:
                rel_path = txt_file.relative_to(input_dir)
                output_file = output_dir / rel_path.with_suffix(".mp3")
            else:
                output_file = output_dir / txt_file.with_suffix(".mp3").name

            if output_file.exists() and output_file.stat().st_size > 0:
                continue

            # 与检查点重建（rebuild_from_cache）共用同一 ID 生成函数，
            # 否则 resume 已恢复的任务不会被这里的去重命中，同一文件会被
            # 注册为两个任务并并发写同一输出路径。
            task_id = make_task_id(txt_file, voice)

            # 断点续传已恢复的任务存在则以恢复为准，跳过本文件避免重复注册
            if task_id in self._tasks:
                continue

            file_text, _encoding = await asyncio.to_thread(read_text_auto, txt_file)
            text_len = len(file_text)

            task = TTSTask(id=task_id, input_file=txt_file, output_file=output_file, voice=voice, text_len=text_len)

            # 预读文本交给 execute 复用：整个批次每个文件只发生一次全量读
            self._remember_text(str(txt_file), file_text)

            self._tasks[task_id] = task
            await self._require_pool().enqueue(task)

            if progress_handler:
                progress_handler.register_task(task_id, txt_file.name)

        if self._checkpoint_manager and self._tasks:
            self._checkpoint_manager.create_checkpoint(input_dir, output_dir, voice, self._tasks)
            await self._save_checkpoint()

    def _build_batch_result(self, total: int, start_time: float) -> BatchResult:
        """汇总任务状态为 BatchResult。"""
        results = []
        for task in self._tasks.values():
            results.append(
                TaskResult(
                    task_id=task.input_file.name,
                    success=task.status == "completed",
                    output_path=task.output_file if task.status == "completed" else None,
                    duration=0,
                    output_size=task.output_file.stat().st_size if task.output_file.exists() else 0,
                    attempts=task.attempts,
                )
            )

        succeeded = sum(1 for r in results if r.success)
        failed = total - succeeded

        return BatchResult(
            total=total, succeeded=succeeded, failed=failed, results=results, duration=time.time() - start_time
        )

    #: 熔断器拒绝（任务未真正到达上游、被 gate 挡回）不消耗 ``max_retries``
    #: 的尝试预算，但也不能无限等待：单个任务最多被挡回 N 次，超过按失败处理。
    _MAX_BREAKER_DEFERRALS = 10

    async def _execute_task_with_retry(self, task: TTSTask, worker_id: str, progress_handler: Any | None = None):
        """执行单个任务：外层按 retry_policy 重试，no_audio 错误走静默重试。

        熔断器拒绝（``TTS_CIRCUIT_OPEN`` / ``CircuitBreakerError``）不是任务
        自身失败：任务根本没发到上游，只是被熔断 gate 挡回。此类结果**不消耗**
        ``max_retries`` 的尝试预算，按熔断器剩余等待时间退避后继续重试，避免
        恢复期把一批本来能成功的任务烧光重试预算、误判永久失败。
        """
        task.status = "running"

        if progress_handler:
            progress_handler.on_task_start(task.id)

        retry_policy = self.retry_policy
        max_retries = retry_policy.max_retries
        no_audio_cfg = self.config.reliability.tts_no_audio

        last_error: str | None = None
        last_was_no_audio = False
        attempt = 0  # 已消耗的真实尝试（0-based，与 _prepare_retry 约定一致）
        breaker_deferrals = 0  # 被熔断 gate 挡回的次数（独立上限，不占尝试预算）

        while attempt <= max_retries:
            task.attempts = attempt + 1

            try:
                result = await self.execute(task.input_file, task.output_file)
            except Exception as e:
                if isinstance(e, CircuitBreakerError):
                    breaker_deferrals += 1
                    if await self._defer_breaker_rejection(task, breaker_deferrals, progress_handler, str(e)):
                        continue
                    await self._handle_task_failure(task, str(e), progress_handler, attempt)
                    return
                last_error = str(e)
                last_was_no_audio = False
                if await self._prepare_retry(
                    task,
                    attempt,
                    max_retries,
                    retry_policy,
                    "任务异常",
                    last_error,
                    progress_handler,
                    delay_override=self._breaker_recovery_delay(),
                    error=e,
                ):
                    attempt += 1
                    continue
                await self._handle_task_failure(task, last_error, progress_handler, attempt)
                return

            if result.success:
                await self._mark_task_completed(task, progress_handler)
                return

            last_error = result.error or last_error
            last_was_no_audio = _is_no_audio_error(result)

            # 熔断器拒绝：不消耗尝试预算，等熔断器可探活后再试。
            if result.error_code == ErrorCodes.TTS_CIRCUIT_OPEN.value:
                breaker_deferrals += 1
                if await self._defer_breaker_rejection(
                    task, breaker_deferrals, progress_handler, result.error or "熔断器开启"
                ):
                    continue
                await self._handle_task_failure(
                    task, f"熔断器持续开启，任务未能执行: {result.error}", progress_handler, attempt
                )
                return

            if last_was_no_audio and no_audio_cfg.enabled:
                if await self._handle_no_audio_retry(task, no_audio_cfg, progress_handler):
                    # 保持既有语义：no_audio 静默重试同样推进外层循环计数
                    # （旧 for-range 循环每轮自增，耗尽后由下方兜底落为失败）。
                    attempt += 1
                    continue
                return

            if await self._prepare_retry(
                task,
                attempt,
                max_retries,
                retry_policy,
                "任务失败",
                result.error or "未知错误",
                progress_handler,
                delay_override=self._breaker_recovery_delay(),
                error=_fatal_error_from_message(result.error),
            ):
                attempt += 1
                continue
            await self._handle_task_failure(
                task, f"重试 {max_retries} 次后仍失败: {result.error}", progress_handler, attempt
            )
            return

        # 外层重试循环耗尽（例如 no_audio 静默重试上限高于外层上限时）：
        # 显式落为失败，避免任务滞留 running。
        if task.status == "running":
            if last_was_no_audio:
                await self._handle_task_failure(
                    task,
                    f"未收到音频响应 (已静默重试 {task.no_audio_retries} 次)",
                    progress_handler,
                    max_retries,
                    skip_quarantine=True,
                )
            else:
                await self._handle_task_failure(
                    task, f"重试 {max_retries} 次后仍失败: {last_error}", progress_handler, max_retries
                )

    async def _defer_breaker_rejection(
        self,
        task: TTSTask,
        deferral_count: int,
        progress_handler: Any | None,
        error_msg: str,
    ) -> bool:
        """熔断 gate 拒绝后的退避等待；返回 True 表示继续重试（不消耗尝试预算）。

        等待时长取自熔断器自身状态：
        - OPEN：冷却期剩余秒数（醒来恰逢 half-open 探活窗口）；
        - HALF_OPEN：正等待（探针名额已满，等在途探针释放）；
        - 状态已恢复/不可用：短退避 0.5s，避免 0 延迟紧循环原地撞 gate。
        """
        if deferral_count > self._MAX_BREAKER_DEFERRALS:
            logger.error(
                "任务 %s 被熔断器挡回 %d 次仍未恢复，按失败处理：%s",
                task.input_file.name,
                deferral_count - 1,
                error_msg,
            )
            return False

        delay = self._breaker_recovery_delay()
        if delay <= 0:
            delay = 0.5

        logger.warning(
            "任务 %s 被熔断器挡回，%.1fs 后重试（不计入重试次数，等待 %d/%d）：%s",
            task.input_file.name,
            delay,
            deferral_count,
            self._MAX_BREAKER_DEFERRALS,
            error_msg,
        )
        if progress_handler:
            progress_handler.on_retry(task.id, task.attempts, error_msg, delay)
        await asyncio.sleep(delay)
        return True

    async def _prepare_retry(
        self,
        task: TTSTask,
        attempt: int,
        max_retries: int,
        retry_policy: RetryPolicy,
        label: str,
        error_msg: str,
        progress_handler: Any | None,
        delay_override: float = 0.0,
        error: Exception | None = None,
    ) -> bool:
        """准备一次重试（日志/回调/计数/退避睡眠）。返回是否继续重试。

        ``delay_override > 0`` 时用其覆盖策略计算的退避时长（用于熔断冷却期，
        让下一次尝试落在 half-open 探活窗口，而非在冷却期内空转）。

        ``error`` 传入原始异常时按**错误性质**判断：配额用尽（QuotaError）与
        永久错误（PermanentError，如模型不存在 / 参数非法）不重试——重试只会
        把额度和时间烧在必然失败的请求上。
        """
        if attempt >= max_retries:
            return False
        if error is not None and not retry_policy.should_retry(attempt, error):
            logger.warning("%s，属不可重试错误，跳过剩余重试：%s", label, error_msg)
            return False

        delay = retry_policy.get_delay(attempt)
        if delay_override > delay:
            delay = delay_override

        if "超时" in error_msg or "timeout" in error_msg.lower():
            logger.warning(
                "%s，%.1fs 后重试 (%d/%d)：%s\n  提示：文本过长或服务器繁忙，建议降低并发数(--concurrency)或音频速度(--rate)",
                label,
                delay,
                attempt + 1,
                max_retries + 1,
                error_msg,
            )
        else:
            logger.warning("%s，%.1fs 后重试 (%d/%d)：%s", label, delay, attempt + 1, max_retries + 1, error_msg)

        if progress_handler:
            progress_handler.on_retry(task.id, attempt + 1, error_msg, delay)
        self.total_retries += 1
        await asyncio.sleep(delay)
        return True

    def _breaker_recovery_delay(self) -> float:
        """熔断器开启/半开期的剩余等待秒数；正常状态或不可用时返回 0。

        - OPEN：冷却期剩余秒数（睡着等冷却结束，落在 half-open 探活窗口）；
        - HALF_OPEN：探针名额已满被拒时返回正等待值（见
          :meth:`CircuitBreaker.retry_in_seconds`），避免被拒任务按 0s 立即
          重试反复撞 gate、烧光重试预算。
        """
        engine = self._engine
        if engine is None:
            return 0.0
        breaker = getattr(engine, "circuit_breaker", None)
        if breaker is None:
            return 0.0
        if not (breaker.is_open() or breaker.is_half_open()):
            return 0.0
        return breaker.retry_in_seconds()

    async def _handle_no_audio_retry(self, task: TTSTask, no_audio_cfg, progress_handler: Any | None) -> bool:
        """no_audio 静默重试。返回 True 表示继续重试，False 表示已按失败处理。"""
        task.no_audio_retries += 1
        if no_audio_cfg.count_in_total_retries:
            self.total_retries += 1

        if task.no_audio_retries <= no_audio_cfg.max_retries:
            logger.debug(
                "任务 %s 未收到音频 (静默重试 %d/%d, %.1fs 后)",
                task.input_file.name,
                task.no_audio_retries,
                no_audio_cfg.max_retries,
                no_audio_cfg.delay_seconds,
            )
            if no_audio_cfg.delay_seconds > 0:
                await asyncio.sleep(no_audio_cfg.delay_seconds)
            return True

        logger.warning(
            "任务 %s 静默重试 %d 次后仍无音频，按失败处理", task.input_file.name, no_audio_cfg.max_retries
        )
        await self._handle_task_failure(
            task,
            f"未收到音频响应 (已静默重试 {no_audio_cfg.max_retries} 次)",
            progress_handler,
            task.attempts,
            skip_quarantine=True,
        )
        return False

    async def _mark_task_completed(self, task: TTSTask, progress_handler: Any | None = None):
        """任务成功：标记完成、回调、按节奏保存检查点。"""
        task.status = "completed"
        logger.info("任务完成：%s (尝试 %d 次)", task.input_file.name, task.attempts)
        if progress_handler:
            progress_handler.on_task_complete(task.id, True)
        await self._save_checkpoint_if_needed(success=True)

    async def _handle_task_failure(
        self,
        task: TTSTask,
        error: str,
        progress_handler: Any | None,
        retry_count: int,
        skip_quarantine: bool = False,
    ):
        """任务失败：标记失败、按需隔离、回调、保存检查点。"""
        task.status = "failed"
        task.error = error
        logger.error("任务失败：%s, 错误：%s", task.input_file.name, error)

        # 注意用 is not None：QuarantineQueue.__bool__ 返回队列是否非空，
        # 旧的 ``if self._quarantine_queue`` 在队列为空时恒为假，导致任务
        # 永远无法进入隔离队列（隔离机制整体失效）。
        if self._quarantine_queue is not None and not skip_quarantine:
            total_tasks = len(self._tasks)
            task_data = {
                "input_file": str(task.input_file),
                "output_file": str(task.output_file),
                "voice": task.voice,
                "text_len": task.text_len,
            }
            quarantined = self._quarantine_queue.add_quarantine(
                task_id=task.id, task_data=task_data, failure_count=task.attempts, total_tasks=total_tasks
            )
            # 成功进入隔离队列标记为 quarantined：检查点据此保留记录，
            # 下次 resume 时按 pending 重新入队重试（而非永久失败）。
            if quarantined:
                task.status = "quarantined"

        if progress_handler:
            progress_handler.on_task_complete(task.id, False, error if not skip_quarantine else None)

        await self._save_checkpoint_if_needed(success=False)

    def _effective_checkpoint_interval(self) -> int:
        """大任务表下放大保存间隔，避免 O(N²) 级累计重写。

        每 5 个任务保存一次在 N=2000 时触发 400 次全表遍历/写盘（累计
        ~22–44 s）。按 N/50 放大间隔后仍保留断点恢复粒度（最多丢约 40 个
        已完成任务的状态，重启后按 pending 重做），写入次数降为 ~N/50。
        """
        return max(self._checkpoint_interval, (len(self._tasks) + 49) // 50)

    async def _save_checkpoint_if_needed(self, success: bool = True):
        if self._checkpoint_manager is None:
            return

        self._tasks_since_checkpoint += 1
        if (
            self._tasks_since_checkpoint >= self._effective_checkpoint_interval()
            and await self._save_checkpoint()
        ):
            self._tasks_since_checkpoint = 0

    async def _save_checkpoint(self) -> bool:
        if self._checkpoint_manager is None:
            return False
        # 后台写盘进行中：跳过本次（后续触发点或批次末尾最终保存会兜底），
        # 避免并发写同一 .tmp 文件/交错序列化。
        if self._checkpoint_saving:
            return False
        try:
            self._checkpoint_saving = True
            self._checkpoint_manager.update_checkpoint(self._tasks)
            payload = self._checkpoint_manager.build_payload()
            if payload is None:
                return False
            ok = await asyncio.to_thread(self._checkpoint_manager.save_payload, payload)
            if ok:
                logger.debug("检查点已保存")
            return bool(ok)
        except Exception as e:
            logger.warning("保存检查点失败: %s", e)
            return False
        finally:
            self._checkpoint_saving = False

    def get_stats(self) -> dict[str, Any]:
        """获取执行器统计信息"""
        total = len(self._tasks)
        completed = sum(1 for t in self._tasks.values() if t.status == "completed")
        failed = sum(1 for t in self._tasks.values() if t.status == "failed")
        quarantined = sum(1 for t in self._tasks.values() if t.status == "quarantined")
        pending = total - completed - failed - quarantined

        stats: dict[str, Any] = {
            "total": total,
            "completed": completed,
            "failed": failed,
            "quarantined": quarantined,
            "pending": pending,
            "total_retries": self.total_retries,
            "is_running": self._is_running,
        }

        if self._quarantine_queue is not None:
            stats["quarantine"] = self._quarantine_queue.get_stats()

        return stats


__all__ = [
    "TTSExecutor",
    "TTSTask",
    "RampUpController",
]
