"""TTS 引擎

封装 Edge TTS 核心处理逻辑，支持分段合成、批量处理、超时控制和重试机制。

Phase 1 升级：
* 通过 :class:`src.engines.client_base.EdgeTTSClient` 抽象与 Edge TTS 通讯
* 集成 :class:`src.cache.multilevel_cache.MultiLevelCache` 实现 L1/L2 缓存
* 暴露 :meth:`TTSEngine.synthesize_stream` 异步流式接口
* 扩展 :class:`EngineStats` 记录缓存命中、错误类型分布

Wave 2 拆分：配置见 :mod:`src.engines.tts_engine_config`，统计见
:mod:`src.engines.tts_metrics`，缓存见 :mod:`src.engines.tts_cache_store`，
客户端包裹见 :mod:`src.engines.tts_client_wrapper`；本模块保留门面职责。
"""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import shutil
import time
from collections.abc import AsyncIterator
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Any

from src.audio.processor import AudioProcessor
from src.cache.multilevel_cache import MultiLevelCache
from src.config import PPCConfig
from src.config.schema import AntiRiskControlConfig
from src.core import BaseEngine
from src.core.exceptions import (
    ErrorCodes,
    NetworkError,
    NoAudioReceivedError,
    PermanentError,
    PPCTimeoutError,
    QuotaError,
    TransientError,
)
from src.engines.client_base import EdgeTTSClient
from src.engines.http_client import EdgeTTSHttpClient
from src.engines.segment_journal import SegmentJournal
from src.engines.tts_cache_store import TTSCacheStore
from src.engines.tts_client_wrapper import TTSClientWrapper
from src.engines.tts_engine_config import (
    DEFAULT_API_CONCURRENCY,
    DEFAULT_CACHE_ENABLED,  # noqa: F401  # re-export：测试与外部调用方依赖
    DEFAULT_CACHE_TTL,  # noqa: F401  # re-export
    DEFAULT_CONCURRENCY,  # noqa: F401  # re-export
    DEFAULT_MAX_SEGMENT_LENGTH,  # noqa: F401  # re-export
    DEFAULT_RATE,
    DEFAULT_RATE_LIMIT,  # noqa: F401  # re-export
    DEFAULT_RETRIES,  # noqa: F401  # re-export
    DEFAULT_SEGMENT_SILENCE_MS,
    DEFAULT_TIMEOUT,  # noqa: F401  # re-export
    DEFAULT_TIMEOUT_MAX,  # noqa: F401  # re-export
    DEFAULT_TIMEOUT_MIN,  # noqa: F401  # re-export
    DEFAULT_TIMEOUT_MODE,  # noqa: F401  # re-export
    DEFAULT_VOICE,
    DEFAULT_VOLUME,
    TTSEngineConfig,
    _normalize_rate,
    build_cache_key,
)
from src.engines.tts_metrics import EngineStats
from src.engines.tts_types import DEFAULT_RESUME_OFFSET, TTSChunk, VoiceInfo
from src.executors.merger import AudioMerger
from src.reliability import (
    ExecutionMetrics,
    ExecutionResult,
    create_network_retry_policy,
    create_tts_circuit_breaker,
)
from src.reliability.circuit import CircuitBreakerError
from src.reliability.rate_limiter import AsyncTokenBucket
from src.text.cast_prosody import compose_pitch, compose_rate, compose_volume
from src.text.normalizer import TextNormalizationConfig, TextNormalizer
from src.text.segmenter import TextSegmenter
from src.timeout import TimeoutCalculator, TimeoutConfig, TimeoutHistory

logger = logging.getLogger(__name__)

#: 角色级韵律在「音色」这一维度上的编码分隔符（不会出现在音色/参数里）
_PROSODY_SEP = "\x1f"


def _remove_tree(root: Path) -> None:
    """逐文件删除目录树（替代 ``shutil.rmtree``）。

    触发条件：某些环境（沙箱 / EDR / 终端防护）对「一次删几十个文件」的批量
    删除会直接中止进程——实测 56 个段缓存文件时 ``rmtree`` 抛 ``SystemExit``，
    整批转换被砍在第 1 章。
    改用逐文件 ``unlink`` 后不再触发，且更耐受 Windows 文件占用。
    """
    try:
        children = sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True)
        for child in children:
            if child.is_dir() and not child.is_symlink():
                child.rmdir()
            else:
                child.unlink(missing_ok=True)
        root.rmdir()
    except OSError as exc:
        logger.warning("清理目录失败 %s: %s", root, exc)


def _prosody_key(voice: str, rate: str, pitch: str, volume: str) -> str:
    """把 (音色, 语速, 音调, 音量) 编成一个分组键。

    合并批次按「键」分组，因此同一音色但语速/音调不同的片段**不会**被合到
    同一批（否则一次请求只能有一个 prosody，必然有角色串味）。
    """
    return _PROSODY_SEP.join((voice, rate, pitch, volume))


def _split_prosody_key(
    key: str, default_rate: str, default_pitch: str, default_volume: str
) -> tuple[str, str, str, str]:
    """解码 ``_prosody_key``；非编码格式则视为纯音色。"""
    parts = key.split(_PROSODY_SEP)
    if len(parts) == 1:
        return key, default_rate, default_pitch, default_volume
    if len(parts) != 4:
        # 1 < 段数 != 4 说明编码时漏了字段（或音色名里混进了分隔符）。
        # 旧实现把整串当音色下发 → 服务端报「voice not found」，
        # 而错误信息里只会出现一串控制字符，极难定位。取第一段当作音色，
        # 至少能合成，同时把问题显式告警出来。
        logger.warning(
            "韵律键段数异常（%d!=4），按音色 '%s' 处理: %r",
            len(parts),
            parts[0],
            key,
        )
        return parts[0], default_rate, default_pitch, default_volume
    voice, rate, pitch, volume = parts
    return voice, rate or default_rate, pitch or default_pitch, volume or default_volume



def _is_same_file(a: Path, b: Path) -> bool:
    """判断两个路径是否指向同一个文件（不抛异常）。

    ``Path.samefile`` 在任一路径不存在时会抛 ``OSError``；这里吞掉并回退到
    路径字符串比较，保证调用方无需处理异常。

    参数:
        a: 路径一。
        b: 路径二。

    返回:
        指向同一文件返回 ``True``。
    """
    try:
        return a.samefile(b)
    except OSError:
        try:
            return a.resolve() == b.resolve()
        except OSError:
            return False


class SegmentMerger:
    """分段合并器：并发合成各分段、命中缓存跳过，校验段数后原子落盘。

    缓存目录：{output_path.parent}/.cache/{output_path.stem}/
    段文件命名：{stem}_seg_{i:03d}.mp3

    段级进度汇报在每个 _synthesize_segment 内部完成，并发段任务期间实时更新。
    """

    def __init__(self, engine: TTSEngine) -> None:
        self._engine = engine

    async def merge_segments(
        self,
        segments: list[str],
        output_path: Path,
        start_time: float,
        disable_timeout: bool = False,
        progress_handler: Any | None = None,
        voices: list[str] | None = None,
    ) -> ExecutionResult[Path]:
        cache_dir = output_path.parent / ".cache" / output_path.stem
        cache_dir.mkdir(parents=True, exist_ok=True)
        # 段级 Journal：打开/新建崩溃安全复用日志（内容寻址 + O(1) 命中）。
        journal = SegmentJournal.open(cache_dir)

        try:
            # 结构化并发：旧实现用 ``asyncio.gather(return_exceptions=False)``，
            # 某段抛异常时 gather 立即向上抛，**其余段任务不被取消**，继续在后台
            # 写 cache_dir —— 上层重试时便会与残留任务并发写同一缓存目录
            # （段文件互相覆盖 / 半写文件被 journal 误判命中）。
            # 这里改为「任一任务异常即取消其余任务并等它们真正退出」。
            segment_tasks = [
                asyncio.create_task(
                    self._engine._synthesize_segment(
                        i,
                        seg,
                        cache_dir=cache_dir,
                        disable_timeout=disable_timeout,
                        progress_handler=progress_handler,
                        journal=journal,
                        voice=(voices[i - 1] if voices and i - 1 < len(voices) else None),
                    )
                )
                for i, seg in enumerate(segments, start=1)
            ]
            results: list[tuple[int, ExecutionResult]] = []
            if segment_tasks:
                try:
                    _done, pending = await asyncio.wait(
                        segment_tasks, return_when=asyncio.FIRST_EXCEPTION
                    )
                except asyncio.CancelledError:
                    # 外层被取消（超时/进程收尾）：同样不能让段任务成为孤儿。
                    for t in segment_tasks:
                        t.cancel()
                    await asyncio.gather(*segment_tasks, return_exceptions=True)
                    raise
                if pending:
                    # FIRST_EXCEPTION 且仍有在途 → 有任务已抛异常：取消其余并
                    # 等待它们真正退出，保证不会有残留写盘任务与后续重试并发。
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                # 按段序取结果：异常在下方按「索引最小」的顺序重新抛出，与原
                # gather 的直接上抛语义一致；被取消（pending）的任务跳过，
                # 避免 CancelledError 掩盖真正的失败原因。段返回 fail 结果
                # （非异常）时保持部分成功语义，由下方逐段判定。
                results = []
                first_error: BaseException | None = None
                for t in segment_tasks:
                    if t.cancelled():
                        continue
                    exc = t.exception()
                    if exc is not None:
                        if first_error is None:
                            first_error = exc
                        continue
                    results.append(t.result())
                if first_error is not None:
                    raise first_error

            temp_files: list[Path] = [cache_dir / f"{output_path.stem}_seg_{i:03d}.mp3" for i, _ in results]
            for i, r in results:
                if not r.success:
                    # NoAudioReceived 是 MUID/UA 侧可恢复状况，需保留专用错误码：
                    # 否则被改写成 SEGMENT_i_FAILED 后，外层既无法走 tts_no_audio
                    # 静默重试，也会把一个空音频段错误地计入全局熔断失败。
                    error_code = (
                        ErrorCodes.TTS_NO_AUDIO_RECEIVED.value
                        if r.error_code == ErrorCodes.TTS_NO_AUDIO_RECEIVED.value
                        else f"SEGMENT_{i}_FAILED"
                    )
                    return ExecutionResult.fail(
                        error=f"分段 {i} 合成失败: {r.error}",
                        error_code=error_code,
                    )

            # 合并/清理缓存目录前先关闭 journal 追加句柄：Windows 上打开中的
            # 文件无法被 unlink/rmtree（WinError 32）。
            journal.close()
            return await self._engine._finalize_merged_audio(output_path, cache_dir, temp_files, start_time)

        except Exception as e:
            logger.error("分段合成异常: %s", e)
            return ExecutionResult.fail(error=str(e), error_code=ErrorCodes.TTS_SEGMENTATION_FAILED.value)
        finally:
            journal.close()
        # 失败/异常时不删 cache_dir，保留供下次重试复用


class TTSEngine(BaseEngine[str, Path]):
    """TTS 引擎

    负责文本到语音的转换，支持:
    - 单段/分段合成
    - 批量处理
    - 动态超时控制
    - 重试和熔断机制
    - 音频质量验证
    - 多级缓存 (L1 内存 + L2 磁盘)
    - 流式合成接口
    """

    def __init__(
        self,
        config: PPCConfig,
        *,
        edge_client: EdgeTTSClient | None = None,
        cache: MultiLevelCache | None = None,
        backend_override: str | None = None,
        proxy_override: str | None = None,
        ua_health_filter: Any | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.tts_config = self._build_tts_config(config)
        # 多角色配音 cast.yml（可选）：加载失败仅警告并回退单音色，不阻断构造。
        self._cast: Any | None = None
        _cast_file = str(getattr(config.tts, "cast_file", "") or "")
        if _cast_file:
            try:
                from src.text.cast import Cast

                self._cast = Cast.load(_cast_file)
                logger.info(
                    "多角色配音已加载 / cast loaded: %s（%d 个角色, narrator=%s）",
                    _cast_file, len(self._cast.roles), self._cast.narrator,
                )
            except Exception as _cast_e:  # noqa: BLE001
                logger.warning("cast.yml 加载失败，回退单音色 / cast load failed: %s", _cast_e)
                self._cast = None
        # AI 引号级标注（按章节指纹缓存）与归属语剥离
        self._annotation_cache: Any | None = None
        self._strip_attribution_cfg: Any | None = None
        _annotate_cfg = getattr(config.tts, "annotate", None)
        if _annotate_cfg is not None and getattr(_annotate_cfg, "enabled", False):
            from src.text.ai_annotate import AnnotationCache

            _dir = str(getattr(_annotate_cfg, "cache_dir", "") or "") or str(
                Path.home() / ".cache" / "ppc" / "annotate"
            )
            self._annotation_cache = AnnotationCache(_dir)
        _strip_cfg = getattr(config.tts, "strip_attribution", None)
        if _strip_cfg is not None and getattr(_strip_cfg, "enabled", False):
            self._strip_attribution_cfg = _strip_cfg

        self.retry_policy = create_network_retry_policy(
            max_retries=config.reliability.network_retry.max_retries,
            base_delay=config.reliability.network_retry.base_delay,
            max_delay=config.reliability.network_retry.max_delay,
            exponential_base=config.reliability.network_retry.exponential_base,
            jitter=config.reliability.network_retry.jitter,
        )
        self.circuit_breaker = create_tts_circuit_breaker(
            failure_threshold=config.reliability.tts_circuit.failure_threshold,
            success_threshold=config.reliability.tts_circuit.success_threshold,
            timeout_seconds=config.reliability.tts_circuit.timeout_seconds,
            half_open_max_calls=config.reliability.tts_circuit.half_open_max_calls,
            window_seconds=config.reliability.tts_circuit.window_seconds,
            trip_strategy=config.reliability.tts_circuit.trip_strategy,
            failure_rate_threshold=config.reliability.tts_circuit.failure_rate_threshold,
            minimum_calls=config.reliability.tts_circuit.minimum_calls,
            slow_call_duration_threshold=config.reliability.tts_circuit.slow_call_duration_threshold,
            slow_call_rate_threshold=config.reliability.tts_circuit.slow_call_rate_threshold,
            consecutive_failure_threshold=config.reliability.tts_circuit.consecutive_failure_threshold,
            half_open_canary_ratio=config.reliability.tts_circuit.half_open_canary_ratio,
        )
        # 共享 registry 实例 + 构造期显式复位：新引擎从干净状态开始，
        # 不继承其它引擎/其它测试积累的熔断历史（注册表不再被覆盖）。
        self.circuit_breaker.reset_sync()
        # NoAudioReceived（空音频）多为 MUID/UA 被限、轮换即可恢复，不代表
        # 服务整体不可用：不计入全局熔断失败统计，交由 tts_no_audio 静默重试 /
        # UA 轮换验证消化（否则 15 并发下一次突发空音频就足以凑满熔断阈值）。
        self.circuit_breaker.exclude_exceptions(NoAudioReceivedError)

        self._timeout_history = TimeoutHistory(max_size=self.tts_config.timeout_history_size)
        # calculator 与 wrapper 共享同一 history 实例：
        # record_timeout 写入的历史可被 adaptive/synthetic 分支读取，
        # 修复"calculator 内部历史永不填充"的死逻辑。
        self._timeout_calculator = TimeoutCalculator(
            TimeoutConfig(
                base_timeout=float(self.tts_config.timeout),
                min_timeout=self.tts_config.timeout_min,
                max_timeout=self.tts_config.timeout_max,
                timeout_mode=self.tts_config.timeout_mode,
                p95_weight=self.tts_config.timeout_p95_weight,
                avg_weight=self.tts_config.timeout_avg_weight,
                safety_margin=self.tts_config.timeout_safety_margin,
                history_min_samples=self.tts_config.timeout_history_min_samples,
                text_factor=self.tts_config.timeout_text_factor,
                audio_factor=self.tts_config.timeout_audio_factor,
                max_history_timeout=self.tts_config.timeout_max_history,
                length_bonus_per_1000=self.tts_config.timeout_length_bonus_per_1000,
                heuristic_grow_factor=self.tts_config.timeout_heuristic_grow_factor,
                heuristic_shrink_ratio=self.tts_config.timeout_heuristic_shrink_ratio,
            ),
            history=self._timeout_history,
        )
        self._audio_processor = AudioProcessor()
        # edge-tts 合成输出为 MP3,分段合并走 AudioMerger
        # (12.x: 同构 MP3 零解码帧拼接,混格式/归一化才回退 pydub);
        # AudioProcessor.merge 只支持 WAV/PCM,否则在打开 mp3 时会因
        # ``wave.Error: # channels not specified`` 失败(实际是输出
        # wave 文件未 setparams 就关闭引发的副作用)。
        self._audio_merger = AudioMerger(
            silence_ms=int(self.tts_config.segment_silence_ms),
            bitrate=self.tts_config.segment_bitrate,
        )
        self._text_segmenter = TextSegmenter.from_config(config.tts)
        self._text_normalizer = self._build_text_normalizer(config)

        # 校验 backend_override 取值（与 AntiRiskControlConfig.backend 同源）
        if backend_override is not None:
            allowed_backends = {"auto", "builtin", "env"}
            if backend_override not in allowed_backends:
                raise ValueError(
                    f"backend_override 必须是 {sorted(allowed_backends)} 之一，得到: {backend_override!r}"
                )

        # 注入 Edge TTS 客户端（默认使用 HTTP 客户端，并消费 anti_risk_config）
        if edge_client is not None:
            if backend_override is not None or proxy_override is not None:
                logger.warning(
                    "edge_client 已由调用方传入，backend_override / proxy_override 将被忽略 / "
                    "edge_client provided, backend_override / proxy_override ignored "
                    "(backend_override=%s, proxy_override=%s)",
                    backend_override,
                    proxy_override,
                )
            self._edge_client: EdgeTTSClient = edge_client
        else:
            if backend_override is not None or proxy_override is not None:
                # 深拷贝避免污染原配置 / deep-copy to avoid mutating the original config
                anti_risk_config: AntiRiskControlConfig = copy.deepcopy(config.tts.anti_risk_control)
                if backend_override is not None:
                    anti_risk_config.backend = backend_override
                if proxy_override is not None:
                    anti_risk_config.proxy = proxy_override
            else:
                anti_risk_config = config.tts.anti_risk_control
            self._edge_client = EdgeTTSHttpClient(
                anti_risk_config=anti_risk_config,
                ua_health_filter=ua_health_filter,
                # backend_plugin 只存在于全局 PPCConfig.tts（TTSEngineConfig 不含该字段），
                # 必须从 self.config 读取——此前误从 self.tts_config 取，getattr 恒得 ""
                # 导致配置的后端插件永远不被传给客户端、始终静默回退 edge_tts。
                backend_plugin=(
                    getattr(getattr(self.config, "tts", None), "backend_plugin", "") or None
                ),
            )

        # 多级缓存（默认使用全局实例）
        self._cache: MultiLevelCache | None = (
            cache if cache is not None else (MultiLevelCache() if self.tts_config.cache_enabled else None)
        )
        # TTS 引擎统计（独立于 base EngineStats）
        self.tts_stats = EngineStats()
        self._client_wrapper = TTSClientWrapper(
            self._edge_client,
            timeout_calculator=self._timeout_calculator,
            timeout_history=self._timeout_history,
            stats=self.tts_stats,
        )
        self._cache_store = TTSCacheStore(
            cache_provider=lambda: self._cache,
            ttl_provider=lambda: self.tts_config.cache_ttl,
        )

        api_concurrency = self.tts_config.api_concurrency or min(DEFAULT_API_CONCURRENCY, self.tts_config.concurrency)
        self._api_semaphore = asyncio.Semaphore(api_concurrency)

        # 按 tts.rate_limit 建立每秒请求令牌桶；rate_limit<=0 或默认高值(100/s)
        # 在常规并发下桶初始即满、acquire 立即返回，仅当用户显式调低时才真正限速。
        rate_limit = self.tts_config.rate_limit
        self._rate_limiter: AsyncTokenBucket | None = (
            AsyncTokenBucket(max_tokens=max(rate_limit, 1), refill_rate=float(rate_limit))
            if rate_limit and rate_limit > 0
            else None
        )
        self._seg_merger = SegmentMerger(self)

        logger.info(
            f"TTS 引擎初始化完成: voice={self.tts_config.voice}, "
            f"Worker并发={self.tts_config.concurrency}, "
            f"API并发={api_concurrency}, "
            f"cache={'on' if self._cache else 'off'}"
        )

    # ------------------------------------------------------------------
    # 配置构建
    # ------------------------------------------------------------------

    def _build_tts_config(self, config: PPCConfig) -> TTSEngineConfig:
        """从全局配置构建 TTS 配置"""
        rate = _normalize_rate(config.tts.rate)
        return TTSEngineConfig(
            voice=config.tts.voice,
            concurrency=config.tts.concurrency,
            retries=config.tts.retries,
            timeout=config.tts.timeout,
            timeout_mode=config.tts.timeout_mode,
            timeout_min=config.tts.timeout_min,
            timeout_max=config.tts.timeout_max,
            max_segment_length=config.tts.max_segment_length,
            rate_limit=config.tts.rate_limit,
            rate=rate,
            pitch=getattr(config.tts, "pitch", "+0Hz"),
            api_concurrency=config.tts.api_concurrency,
            segment_silence_ms=getattr(config.tts, "segment_silence_ms", DEFAULT_SEGMENT_SILENCE_MS),
            segment_bitrate=getattr(config.tts, "segment_bitrate", "48k"),
            timeout_multiplier=getattr(config.tts, "timeout_multiplier", 1.0),
            timeout_history_size=getattr(config.tts, "timeout_history_size", 100),
            timeout_p95_weight=getattr(config.tts, "timeout_p95_weight", 0.6),
            timeout_avg_weight=getattr(config.tts, "timeout_avg_weight", 0.4),
            timeout_safety_margin=getattr(config.tts, "timeout_safety_margin", 1.2),
            timeout_history_min_samples=getattr(config.tts, "timeout_history_min_samples", 10),
            timeout_text_factor=getattr(config.tts, "timeout_text_factor", 0.01),
            timeout_audio_factor=getattr(config.tts, "timeout_audio_factor", 0.5),
            timeout_max_history=getattr(config.tts, "timeout_max_history", 300.0),
            timeout_length_bonus_per_1000=getattr(config.tts, "timeout_length_bonus_per_1000", 10.0),
            timeout_heuristic_grow_factor=getattr(config.tts, "timeout_heuristic_grow_factor", 1.25),
            timeout_heuristic_shrink_ratio=getattr(config.tts, "timeout_heuristic_shrink_ratio", 0.8),
        )

    def _build_text_normalizer(self, config: PPCConfig) -> TextNormalizer:
        """从配置构建文本规范化器。

        字幕模式（``tts.merge_cut.subtitle_output``）下强制保留中文标点：
        默认的「标点规范化」会把 ``。！？`` 换成半角 ``.!?``，服务端据此
        不再切句，``SentenceBoundary`` 退化成整段一条 → 字幕时间轴失真
        （实测 3240 字只给 1 条 cue）。该模式下不改用户配置文件，仅本次
        构建时关闭这一项。
        """
        text_norm_config = getattr(config.tts, "text_normalization", None)
        if text_norm_config is None:
            return TextNormalizer()

        merge_cut_cfg = getattr(config.tts, "merge_cut", None)
        keep_punctuation = bool(getattr(merge_cut_cfg, "subtitle_output", False))
        punctuation_normalization = getattr(text_norm_config, "enable_punctuation_normalization", True)
        if keep_punctuation and punctuation_normalization:
            logger.info("字幕模式：关闭标点规范化（保留中文句末标点以保证分句正确）")
            punctuation_normalization = False

        return TextNormalizer(
            TextNormalizationConfig(
                enable_whitespace_normalization=getattr(text_norm_config, "enable_whitespace_normalization", True),
                enable_linebreak_normalization=getattr(text_norm_config, "enable_linebreak_normalization", True),
                enable_punctuation_normalization=punctuation_normalization,
                enable_trim_whitespace=getattr(text_norm_config, "enable_trim_whitespace", True),
                enable_empty_line_normalization=getattr(text_norm_config, "enable_empty_line_normalization", True),
                enable_ssml_xml_cleaning=getattr(text_norm_config, "enable_ssml_xml_cleaning", False),
                max_consecutive_empty_lines=getattr(text_norm_config, "max_consecutive_empty_lines", 2),
            )
        )

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """初始化引擎"""
        await super().initialize()
        logger.info(f"TTS引擎初始化完成: voice={self.tts_config.voice}")

    async def cleanup(self) -> None:
        """清理引擎资源"""
        if self._cache is not None:
            try:
                self._cache.flush()
            except Exception as exc:  # noqa: BLE001 - 收尾落盘失败不应阻断清理
                logger.debug("刷新磁盘缓存元数据失败: %s", exc)
        await super().cleanup()
        await self._client_wrapper.cleanup()
        logger.info("TTS引擎已清理")

    async def process(self, input_data: str, /, **kwargs: Any) -> Path:
        """处理输入数据并返回结果（统一接口）"""
        output_path = kwargs.get("output_path")
        if not output_path:
            raise ValueError("output_path is required")

        result = await self.synthesize_segmented(input_data, output_path)
        if not result.success:
            raise RuntimeError(result.error or "Synthesis failed")
        if result.data is None:
            raise RuntimeError("Synthesis returned no output path")
        return result.data

    # ------------------------------------------------------------------
    # 缓存工具
    # ------------------------------------------------------------------

    def _cache_lookup(self, cache_key: str) -> Path | None:
        """从缓存中查找结果文件路径。"""
        return self._cache_store.lookup(cache_key)

    def _backend_cache_tag(self) -> str:
        """缓存键中的**后端标识**。

        不同后端（内置 edge / ``openai_http`` / 扩展注册的 ``ppc.tts.v1`` 后端）
        对同一文本与音色产出的音频完全不同，必须隔离键空间，否则切换
        ``tts.backend_plugin`` 后会命中另一后端的缓存产物（静默输出错误音频，
        且 L2 磁盘缓存会跨进程固化该错配）。

        ``backend_plugin`` 未配置时归为 ``edge``，与已落盘的旧缓存条目
        （键中不含后端段）保持隔离。

        返回:
            用于拼入缓存键的后端短标识。
        """
        plugin = str(
            getattr(getattr(self.config, "tts", None), "backend_plugin", "") or ""
        ).strip()
        return plugin or "edge"

    def _store_cache(self, cache_key: str, path: Path) -> None:
        """将成功合成的文件路径写入缓存。"""
        self._cache_store.store(cache_key, path)

    # ------------------------------------------------------------------
    # 合成入口
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 多角色配音（cast.yml）音色解析
    # ------------------------------------------------------------------

    def _resolve_voice(self, text: str) -> str:
        """按 cast 判定文本音色；无 cast 时恒定返回 ``tts.voice``。

        cast 激活时逐段决定音色（分段粒度，见 :class:`src.text.cast.Cast`）；
        缓存键已含 voice，故不同角色音色天然隔离、互不串音。
        """
        if self._cast is not None and self._cast.roles:
            try:
                return self._cast.voice_for(text, self.tts_config.voice)
            except Exception:  # noqa: BLE001
                return self.tts_config.voice
        return self.tts_config.voice

    async def synthesize(
        self,
        text: str,
        output_path: Path,
        disable_timeout: bool = False,
        **_private: Any,
    ) -> ExecutionResult[Path]:
        """合成语音

        所有 API 请求都经过 _api_semaphore 控制，确保总并发数严格受限。

        ``_private`` 接收内部参数 ``_skip_circuit_gate``（多段文件已在文件级
        做过单次熔断 gate，内部各段不再重复入闸）、``_voice``（多角色轮次
        显式音色；缺省则按 cast 首说话人探测 / 配置音色）与
        ``_semaphore_acquired``（调用方已持有 ``_api_semaphore``，此处不再
        重复获取 —— 该信号量不可重入，且段级超时需在**拿到闸门之后**才开始
        计时，否则排队时间会被算进超时）。
        """
        _skip_circuit_gate = bool(_private.get("_skip_circuit_gate", False))
        _semaphore_acquired = bool(_private.get("_semaphore_acquired", False))
        # 段级临时文件用完即随缓存目录删除：跳过写入 L2 缓存（条目会悬空），
        # 但仍保留查表命中（重复文本可复用缓存音频，复制到临时文件）。
        _skip_cache_store = bool(_private.get("_skip_cache_store", False))
        # 需要 boundary 元数据（字幕/合并切分）时必须真正走一次网络合成：
        # 缓存命中只复制音频、不产生 WordBoundary/SentenceBoundary，
        # 会让时间轴为空、字幕与切分失效。
        _no_cache = bool(_private.get("_no_cache", False))
        start_time = time.time()
        # 显式音色（多角色轮次穿透）优先；否则按 cast 首说话人探测 / 配置音色。
        # 多角色路径传的是 _prosody_key（音色+语速+音调+音量），此处解回四元组，
        # 使每个角色真正用上自己的韵律。
        _explicit_voice = _private.get("_voice")
        if _explicit_voice:
            voice, rate, pitch, volume = _split_prosody_key(
                str(_explicit_voice),
                self.tts_config.rate,
                self.tts_config.pitch,
                self.tts_config.volume,
            )
        else:
            voice = self._resolve_voice(text)
            rate, pitch, volume = (
                self.tts_config.rate,
                self.tts_config.pitch,
                self.tts_config.volume,
            )
        normalized_text = ""
        cache_key = ""
        # 预初始化以避免 disable_timeout=True 分支下未赋值，
        # 导致下方 except asyncio.TimeoutError 处理器触发 NameError 掩盖真实超时。
        timeout_seconds = 0.0

        gate = nullcontext() if _semaphore_acquired else self._api_semaphore
        async with gate:
            try:
                if not text or not text.strip():
                    return ExecutionResult.fail(error="文本内容为空", error_code=ErrorCodes.EMPTY_CONTENT.value)

                normalized_text = self._text_normalizer.normalize(text)
                if not normalized_text or not normalized_text.strip():
                    return ExecutionResult.fail(
                        error="文本内容为空（规范化后）",
                        error_code=ErrorCodes.EMPTY_CONTENT.value,
                    )

                cache_key = build_cache_key(
                    voice,
                    normalized_text,
                    rate,
                    volume,
                    self._backend_cache_tag(),
                    pitch,
                )
                cached_path = None if _no_cache else self._cache_lookup(cache_key)
                if cached_path is not None:
                    self.tts_stats.record_cache_hit()
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    # 同路径重跑（输出路径与缓存条目指向同一文件）时
                    # shutil.copy 会抛 SameFileError；此前被下面的 broad except
                    # 吞掉并回退到重新合成，导致该主场景下缓存 100% 失效。
                    if _is_same_file(cached_path, output_path):
                        metrics = ExecutionMetrics(
                            duration=time.time() - start_time,
                            bytes_processed=output_path.stat().st_size,
                        )
                        logger.debug(f"TTS 缓存命中（同路径，无需复制）: key={cache_key[:32]}...")
                        return ExecutionResult.ok(output_path, metrics)
                    try:
                        shutil.copy(cached_path, output_path)
                    except Exception as e:  # noqa: BLE001
                        logger.debug(f"缓存复制失败，回退合成: {e}")
                    else:
                        metrics = ExecutionMetrics(
                            duration=time.time() - start_time,
                            bytes_processed=output_path.stat().st_size,
                        )
                        logger.debug(f"TTS 缓存命中: key={cache_key[:32]}...")
                        return ExecutionResult.ok(output_path, metrics)

                self.tts_stats.record_cache_miss()

                output_path.parent.mkdir(parents=True, exist_ok=True)

                if self._rate_limiter is not None:
                    await self._rate_limiter.acquire()

                if not disable_timeout:
                    timeout_seconds = self._calculate_timeout(normalized_text)

                async def _edge_synthesize() -> int:
                    """延迟创建 Edge 合成协程。

                    仅当熔断器放行（gate 通过）后才真正创建协程对象，
                    避免熔断拒绝时遗留 ``coroutine was never awaited``
                    告警与无用的协程/连接资源。
                    """
                    # boundary_sink 仅在合并截断路径传入：默认路径不传，
                    # 保持与既有客户端实现（含测试里的显式子类）签名兼容。
                    extra: dict[str, Any] = {}
                    _boundary_sink = _private.get("_boundary_sink")
                    if _boundary_sink is not None:
                        extra["boundary_sink"] = _boundary_sink
                    # 音调仅在非默认值时下发：既让「默认路径」与既有客户端实现
                    # （含测试里的显式签名假客户端）完全兼容，又保证角色级
                    # pitch 真正生效。
                    if pitch and pitch != "+0Hz":
                        extra["pitch"] = pitch
                    call = self._edge_client.synthesize_to_file(
                        normalized_text,
                        output_path,
                        voice,
                        rate=rate,
                        volume=volume,
                        last_chunk_offset=DEFAULT_RESUME_OFFSET,
                        **extra,
                    )
                    if disable_timeout:
                        written_result = await call
                    else:
                        written_result = await asyncio.wait_for(call, timeout=timeout_seconds)
                    if not isinstance(written_result, int) or written_result <= 0:
                        # 0 字节 = 空音频（NoAudioReceived 的另一种表现）：转成专用
                        # 异常，由熔断器排除（不计失败）并走 tts_no_audio 静默重试。
                        raise NoAudioReceivedError("Edge TTS returned 0 bytes of audio")
                    return written_result

                # 文件级单次 gate：分段路径由 synthesize_segmented 统一入闸后，
                # 各段到这里只做 API 调用不再重复走熔断；单段路径仍在此入闸。
                if _skip_circuit_gate:
                    written = await _edge_synthesize()
                else:
                    written = await self.circuit_breaker.call(
                        _edge_synthesize,
                        evaluate=lambda w: self._audio_ok(w, output_path),
                    )
                self.tts_stats.bytes_synthesized += written

                valid, error_msg = self._audio_processor.validate(output_path)
                if not valid:
                    self._record_timeout(normalized_text, time.time() - start_time, success=False)
                    self.tts_stats.record_error(RuntimeError(error_msg or "音频校验失败"))
                    return ExecutionResult.fail(
                        error=f"音频文件生成失败：{error_msg}",
                        error_code=ErrorCodes.TTS_SYNTHESIS_FAILED.value,
                    )

                actual_time = time.time() - start_time
                self._record_timeout(normalized_text, actual_time, success=True)

                # 缓存写入键必须用**实际产出音频的语音**：voice_fallbacks 触发时
                # 客户端内部已换用回退语音，若仍按请求语音归档，后续该语音的请求
                # 会命中缓存并静默返回另一语音的音频（且写入 L2 磁盘缓存跨进程固化）。
                # 查表仍用请求语音的 key —— 回退产物不存该 key，因此下次会重新合成
                # （宁可重复合成，也不返回错误语音）。
                effective_voice = (
                    getattr(self._edge_client, "last_effective_voice", None) or voice
                )
                if effective_voice != voice:
                    logger.warning(
                        "语音回退生效：请求 %r 实际使用 %r；缓存按实际语音归档（不写入请求语音键）",
                        voice,
                        effective_voice,
                    )
                    store_key = build_cache_key(
                        effective_voice,
                        normalized_text,
                        rate,
                        volume,
                        self._backend_cache_tag(),
                        pitch,
                    )
                else:
                    store_key = cache_key
                if not _skip_cache_store:
                    self._store_cache(store_key, output_path)

                metrics = ExecutionMetrics(
                    duration=actual_time,
                    bytes_processed=output_path.stat().st_size,
                )
                return ExecutionResult.ok(output_path, metrics)

            except TimeoutError:
                self.tts_stats.record_error(PPCTimeoutError("TTS 合成超时"))
                self._record_timeout(normalized_text, time.time() - start_time, success=False, timeout_occurred=True)
                return ExecutionResult.fail(
                    error=f"TTS 合成超时 (timeout={timeout_seconds:.1f}s)",
                    error_code=ErrorCodes.TTS_SYNTHESIS_FAILED.value,
                )
            except (TransientError, PermanentError, QuotaError, NetworkError) as e:
                self.tts_stats.record_error(e)
                return self._classify_error_result(e)
            except CircuitBreakerError as e:
                # 熔断器拒绝（open / half-open 无探针配额）：冷却期内的重试只会被
                # gate 瞬间拒绝，返回专用错误码让上层按剩余冷却时长调度退避，
                # 待冷却期结束后下一次尝试即成为真正的探活调用。
                remaining = self.circuit_breaker.retry_in_seconds()
                self.tts_stats.record_error(e)
                logger.warning(
                    "TTS 熔断器 %s %s，约 %.0fs 后恢复探活",
                    e.breaker_name or "tts",
                    self.circuit_breaker.state.value,
                    remaining,
                )
                return ExecutionResult.fail(
                    error=f"熔断器 {e.breaker_name or 'tts'} 开启，{remaining:.0f}s 后重试",
                    error_code=ErrorCodes.TTS_CIRCUIT_OPEN.value,
                )
            except FileNotFoundError:
                self.tts_stats.record_error(FileNotFoundError("文件不存在"))
                logger.error(f"文件路径不存在: {output_path}")
                return ExecutionResult.fail(
                    error=f"输出路径不存在: {output_path}",
                    error_code=ErrorCodes.FILE_NOT_FOUND.value,
                )
            except PermissionError:
                self.tts_stats.record_error(PermissionError("权限不足"))
                logger.error(f"文件写入权限不足: {output_path}")
                return ExecutionResult.fail(
                    error=f"文件写入权限不足: {output_path}",
                    error_code=ErrorCodes.FILE_PERMISSION_DENIED.value,
                )
            except Exception as e:
                self.tts_stats.record_error(e)
                logger.error(f"TTS合成失败: {e}")
                return ExecutionResult.fail(error=str(e), error_code=ErrorCodes.TTS_SYNTHESIS_FAILED.value)

    def _classify_error_result(self, exc: BaseException) -> ExecutionResult[Path]:
        """根据异常类型返回对应的 ExecutionResult。"""
        return TTSClientWrapper.classify_error_result(exc)

    def _audio_ok(self, written: Any, output_path: Path) -> bool:
        """熔断器 evaluate 回调：把依赖层失败计入熔断统计。

        - ``written <= 0`` → Edge 返回零字节（NoAudioReceived 场景）
        - 文件不存在 / 过小 / 后缀非法 → 音频校验失败

        任一情况返回 False，``CircuitBreaker.call`` 会将其计为一次失败
        （配合 ``evaluate`` 参数实现"业务失败计入熔断"）。
        """
        if not isinstance(written, int) or written <= 0:
            return False
        valid, _ = self._audio_processor.validate(output_path)
        return valid

    def _calculate_timeout(self, text: str) -> float:
        """根据当前 timeout_mode 计算超时时间。

        支持 fixed / auto / adaptive 三种模式，结果会乘以 timeout_multiplier。
        """
        return self._client_wrapper.calculate_timeout(self.tts_config, text)

    def _record_timeout(
        self,
        text: str,
        actual_time: float,
        success: bool,
        timeout_occurred: bool = False,
    ) -> None:
        """记录超时历史"""
        self._client_wrapper.record_timeout(text, actual_time, success, timeout_occurred)

    # ------------------------------------------------------------------
    # 流式合成
    # ------------------------------------------------------------------

    async def synthesize_stream(
        self,
        text: str,
        *,
        rate: str | None = None,
        volume: str | None = None,
        last_chunk_offset: int = DEFAULT_RESUME_OFFSET,
    ) -> AsyncIterator[TTSChunk]:
        """异步流式合成接口。

        直接 yield :class:`TTSChunk`，调用方负责拼装或缓存。
        """
        rate = _normalize_rate(rate) if rate is not None else self.tts_config.rate
        volume = volume if volume is not None else self.tts_config.volume
        voice = self._resolve_voice(text)  # cast 多角色：按本文本定音色

        normalized = self._text_normalizer.normalize(text) if text else ""
        if not normalized.strip():
            raise PermanentError("文本内容为空（规范化后）")

        try:
            async for chunk in self._edge_client.synthesize_stream(
                normalized,
                voice,
                rate=rate,
                volume=volume,
                last_chunk_offset=last_chunk_offset,
            ):
                if chunk.type == "audio":
                    self.tts_stats.stream_chunks += 1
                    self.tts_stats.bytes_synthesized += len(chunk.data)
                yield chunk
        except (TransientError, PermanentError, QuotaError, NetworkError) as e:
            self.tts_stats.record_error(e)
            raise

    # ------------------------------------------------------------------
    # 分段合成
    # ------------------------------------------------------------------

    async def synthesize_segmented(
        self,
        text: str,
        output_path: Path,
        disable_timeout: bool = False,
        progress_handler: Any | None = None,
        segments: list[str] | None = None,
    ) -> ExecutionResult[Path]:
        """分段合成语音

        synthesize 内部已有 _api_semaphore 控制，无需额外信号量。
        串行处理可降低风控概率并简化临时文件管理。
        """
        start_time = time.time()

        try:
            if not text or not text.strip():
                return ExecutionResult.fail(error="文本内容为空", error_code=ErrorCodes.EMPTY_CONTENT.value)

            # 多角色配音：轮次级切分（绕过下方 len<=max 单次快捷路径——短文本
            # 也常混合旁白+多人对白，必须逐轮次换音色）。
            if self._cast is not None and self._cast.roles:
                return await self._synthesize_cast(
                    text, output_path, start_time, disable_timeout, progress_handler
                )

            if segments is None:
                if len(text) <= self.tts_config.max_segment_length:
                    return await self.synthesize(text, output_path, disable_timeout=disable_timeout)
                segments = self._text_segmenter.split(text, self.tts_config.max_segment_length)
            if not segments:
                return ExecutionResult.fail(error="文本分段失败", error_code=ErrorCodes.TTS_SEGMENTATION_FAILED.value)

            if len(segments) == 1:
                return await self.synthesize(segments[0], output_path, disable_timeout=disable_timeout)

            return await self._merge_segments_gated(
                segments,
                output_path,
                start_time,
                disable_timeout=disable_timeout,
                progress_handler=progress_handler,
            )

        except Exception as e:
            logger.error(f"分段TTS合成失败: {e}")
            return ExecutionResult.fail(error=str(e), error_code=ErrorCodes.TTS_SEGMENTATION_FAILED.value)

    # ------------------------------------------------------------------
    # 多角色配音：轮次级合成
    # ------------------------------------------------------------------

    def _turns_for(self, text: str) -> list[Any]:
        """取本章轮次：AI 标注命中则按标注重建，否则回退正则匹配器。

        最后按配置剥离「李明说道：」这类归属语（只动旁白轮次，台词永不触碰）。
        """
        from src.text.ai_annotate import roles_signature
        from src.text.annotate import strip_attribution, turns_from_speakers

        turns: list[Any] | None = None
        if self._annotation_cache is not None and self._cast is not None:
            speakers = self._annotation_cache.get(
                text, roles_signature(self._cast.role_table())
            )
            if speakers:
                try:
                    turns = turns_from_speakers(text, speakers)
                    logger.debug("使用 AI 标注: %d 个引号 → %d 轮次", len(speakers), len(turns))
                except ValueError as exc:
                    logger.warning("标注与正文不匹配，回退正则匹配器: %s", exc)

        if turns is None:
            turns = self._cast.split_turns(text)  # type: ignore[union-attr]

        if self._strip_attribution_cfg is not None and self._cast is not None:
            turns, touched = strip_attribution(
                turns,
                list(self._cast.roles),
                mode=str(getattr(self._strip_attribution_cfg, "mode", "pure")),
            )
            if touched:
                logger.info("已剥离 %d 处归属语（mode=%s）", touched, self._strip_attribution_cfg.mode)

        return turns

    def _expand_turns(self, turns: list[Any]) -> tuple[list[str], list[str]]:
        """轮次 → (segments, voices)：长轮次内部按 max_segment_length 再切。

        每个轮次单一说话人，故其内部切出的所有块继承同一音色；相邻同说话人
        轮次已在解析器合并，此处保证 ``len(segments) == len(voices)``。
        """
        max_len = self.tts_config.max_segment_length
        segments: list[str] = []
        voices: list[str] = []
        for t in turns:
            # 角色级 prosody：全局值 + cast 里的偏移（未配置则等于全局）
            voice, profile = self._cast.profile_for(  # type: ignore[union-attr]
                t.speaker, self.tts_config.voice
            )
            voice = _prosody_key(
                voice,
                compose_rate(self.tts_config.rate, profile.get("rate")),
                compose_pitch(self.tts_config.pitch, profile.get("pitch")),
                compose_volume(self.tts_config.volume, profile.get("volume")),
            )
            text = t.text or ""
            if not text.strip():
                continue
            # 长轮次复用既有分段器（OOV 过滤 + 标点切分），全部继承该音色
            pieces = self._text_segmenter.split(text, max_len) if len(text) > max_len else [text.strip()]
            for piece in pieces:
                if piece and piece.strip():
                    segments.append(piece.strip())
                    voices.append(voice)
        return segments, voices

    async def _synthesize_cast(
        self,
        text: str,
        output_path: Path,
        start_time: float,
        disable_timeout: bool,
        progress_handler: Any | None,
    ) -> ExecutionResult[Path]:
        """轮次级多角色合成：切轮次 → 显式音色穿透 → 单段或合并。

        ``tts.merge_cut.enabled`` 时改走合并截断路径（同音色相邻片段合并成
        一次请求，再按 boundary 时间戳切回各片段）；否则维持逐片段合成。
        """
        try:
            merge_cfg = getattr(getattr(self.config, "tts", None), "merge_cut", None)
            if merge_cfg is not None and merge_cfg.enabled:
                return await self._synthesize_cast_merged(
                    text, output_path, start_time, disable_timeout, progress_handler
                )

            turns = self._turns_for(text)
            segments, voices = self._expand_turns(turns)
            if not segments:
                return ExecutionResult.fail(error="文本分段失败", error_code=ErrorCodes.TTS_SEGMENTATION_FAILED.value)
            logger.debug(
                "轮次级配音: %d 轮次 → %d 段", len(turns), len(segments)
            )
            if len(segments) == 1:
                return await self.synthesize(
                    segments[0], output_path, disable_timeout=disable_timeout, _voice=voices[0]
                )
            return await self._merge_segments_gated(
                segments,
                output_path,
                start_time,
                disable_timeout=disable_timeout,
                progress_handler=progress_handler,
                voices=voices,
            )
        except Exception as e:  # noqa: BLE001
            logger.error(f"轮次级配音合成失败: {e}")
            return ExecutionResult.fail(error=str(e), error_code=ErrorCodes.TTS_SEGMENTATION_FAILED.value)

    # ------------------------------------------------------------------
    # 多角色配音：合并同音色片段 + 字幕时间截断
    # ------------------------------------------------------------------

    async def _synthesize_cast_merged(
        self,
        text: str,
        output_path: Path,
        start_time: float,
        disable_timeout: bool,
        progress_handler: Any | None,
    ) -> ExecutionResult[Path]:
        """合并截断路径（按角色池）。

        流程：切轮次 → **按音色分池**，池内每 ``max_merge_pieces`` 段编成一批
        （同一角色的多句话可跨原文位置合批）→ 逐批合成（收集 boundary）→
        按时间戳切回各片段 → 以**原始片段下标**命名的 ``_seg_XXX.mp3`` 落盘
        → 按下标顺序合并，原文顺序由此还原。

        片文件名与旧路径一致，故 ``SegmentJournal`` / 断点续传 / 缓存语义
        完全不变。

        任何一步无法可靠完成（boundary 缺失、对齐失败、切分失败）→ 该批
        回退逐片段合成，**宁可不优化，绝不切错音**。
        """
        from src.audio.mp3_cut import cut_by_ticks, frame_offsets
        from src.engines.segment_timeline import BoundaryCue, SegmentTimeline
        from src.text.merge_planner import plan_merge

        cfg = self.config.tts.merge_cut
        turns = self._turns_for(text)
        segments, voices = self._expand_turns(turns)
        if not segments:
            return ExecutionResult.fail(error="文本分段失败", error_code=ErrorCodes.TTS_SEGMENTATION_FAILED.value)

        plan = plan_merge(
            segments,
            voices,
            max_chars=cfg.max_merge_chars,
            max_bytes=cfg.max_merge_bytes,
            max_pieces=cfg.max_merge_pieces,
            only_short=cfg.only_short_segments,
            scope=getattr(cfg, "merge_scope", "pool"),
        )
        logger.info(
            "合并截断: %d 段 → %d 请求（省 %d，%.0f%%；其中 %d 批为真合并，范围=%s）",
            plan.segment_count,
            plan.request_count,
            plan.saved,
            plan.saved_ratio * 100,
            plan.merged_requests,
            getattr(cfg, "merge_scope", "pool"),
        )

        cache_dir = output_path.parent / ".cache" / output_path.stem
        cache_dir.mkdir(parents=True, exist_ok=True)
        journal = SegmentJournal.open(cache_dir)
        silence_ms = int(self.tts_config.segment_silence_ms)

        piece_paths: dict[int, Path] = {}
        # 字幕：每片的绝对起点（tick）与片内 cue（相对本片起点的 tick）
        piece_cues: dict[int, tuple[int, list[BoundaryCue]]] = {}
        name = output_path.stem

        def _seg_path(piece_idx: int) -> Path:
            return cache_dir / f"{name}_seg_{piece_idx + 1:03d}.mp3"

        def _sig_kwargs(key: str) -> dict[str, Any]:
            voice, rate, pitch, volume = _split_prosody_key(
                key,
                self.tts_config.rate,
                self.tts_config.pitch,
                self.tts_config.volume,
            )
            return {
                "voice": voice,
                "rate": rate,
                "pitch": pitch,
                "volume": volume,
            }

        def _already_done(req: Any) -> bool:
            for k, piece_idx in enumerate(req.piece_indices):
                p = _seg_path(piece_idx)
                if not (p.exists() and p.stat().st_size > 0):
                    return False
                if not journal.verify(
                    piece_idx + 1, p, req.pieces[k], **_sig_kwargs(req.voice)
                ):
                    return False
            return True

        async def _synth_one_piece(
            piece_idx: int,
            piece_text: str,
            voice: str,
            *,
            boundary_sink: Any | None = None,
        ) -> None:
            """回退/单片路径：该片段单独合成。

            需要 boundary（字幕）时必须绕开段缓存：缓存里只有音频没有 cue，
            命中缓存会让这一片的字幕静默消失、后续片的时间轴整体前移。
            """
            if boundary_sink is not None:
                with suppress(OSError):
                    _seg_path(piece_idx).unlink(missing_ok=True)
            _, res = await self._synthesize_segment(
                piece_idx + 1,
                piece_text,
                cache_dir=cache_dir,
                disable_timeout=disable_timeout,
                progress_handler=progress_handler,
                journal=journal,
                voice=voice,
                boundary_sink=boundary_sink,
            )
            if not res.success or res.data is None:
                raise RuntimeError(res.error or f"分段 {piece_idx + 1} 合成失败")
            piece_paths[piece_idx] = _seg_path(piece_idx)

        def _record_whole_piece_cues(piece_idx: int, timeline: Any) -> None:
            """单片场景：整段音频即本片，cue 相对本片起点已是原值。"""
            if timeline is None or timeline.is_empty:
                return
            walked = frame_offsets(_seg_path(piece_idx).read_bytes())
            if walked is None:
                return
            params = walked[3]
            ticks_per_frame = 10_000_000 * params.samples_per_frame // params.sample_rate
            total_ticks = len(walked[0]) * ticks_per_frame
            piece_cues[piece_idx] = (0, total_ticks, list(timeline.cues))

        async def _run_request(order: int, req: Any) -> None:
            # 需要字幕时不能走「已全部完成」的跳过路径：段缓存没有 boundary，
            # 跳过会让这一批的 cue 全部丢失、且后续片起点整体前移。
            if _already_done(req) and not cfg.subtitle_output:
                for piece_idx in req.piece_indices:
                    piece_paths[piece_idx] = _seg_path(piece_idx)
                if progress_handler:
                    for _ in req.piece_indices:
                        progress_handler.on_segment_complete(success=True)
                return

            if not req.is_merged:
                # 单片也收集时间轴：字幕输出不应依赖「是否发生合并」
                one_timeline = SegmentTimeline() if cfg.subtitle_output else None
                await _synth_one_piece(
                    req.piece_indices[0],
                    req.pieces[0],
                    req.voice,
                    boundary_sink=one_timeline.feed_chunk if one_timeline is not None else None,
                )
                if one_timeline is not None:
                    _record_whole_piece_cues(req.piece_indices[0], one_timeline)
                return

            tmp = cache_dir / f"{name}_merge_{order:03d}.mp3"
            timeline = SegmentTimeline()
            async with self._api_semaphore:
                if disable_timeout:
                    result = await self.synthesize(
                        req.merged_text,
                        tmp,
                        disable_timeout=True,
                        _skip_circuit_gate=True,
                        _voice=req.voice,
                        _semaphore_acquired=True,
                        _boundary_sink=timeline.feed_chunk,
                        _no_cache=True,
                    )
                else:
                    try:
                        result = await asyncio.wait_for(
                            self.synthesize(
                                req.merged_text,
                                tmp,
                                disable_timeout=False,
                                _skip_circuit_gate=True,
                                _voice=req.voice,
                                _semaphore_acquired=True,
                                _boundary_sink=timeline.feed_chunk,
                                _no_cache=True,
                            ),
                            timeout=self._calculate_timeout(req.merged_text),
                        )
                    except TimeoutError:
                        result = None

            if result is None or not result.success or not tmp.exists():
                if progress_handler:
                    for _ in req.piece_indices:
                        progress_handler.on_segment_complete(success=False, error="合并请求失败")
                if not cfg.fallback_to_per_piece:
                    raise RuntimeError("合并请求失败且未启用逐片段回退")
                for k, piece_idx in enumerate(req.piece_indices):
                    await _synth_one_piece(piece_idx, req.pieces[k], req.voice)
                return

            # 时间轴对齐 → 帧对齐切分；任一失败即回退逐片段
            data = tmp.read_bytes()
            starts = timeline.piece_starts(list(req.pieces))
            slices = cut_by_ticks(data, starts) if starts else None
            walked = frame_offsets(data)

            if slices is None or len(slices) != req.piece_count or walked is None:
                logger.info(
                    "合并批 %d 对齐/切分失败（cue=%d），回退逐片段合成",
                    order,
                    len(timeline.cues),
                )
                if not cfg.fallback_to_per_piece:
                    raise RuntimeError("字幕对齐失败且未启用逐片段回退")
                for k, piece_idx in enumerate(req.piece_indices):
                    # 回退时也要采 cue：否则这一批的全部字幕会静默丢失
                    # （实测 20 章只覆盖 71% 音频）。这里删掉已缓存的段文件，
                    # 强制重新合成以拿到 boundary —— 回退本身已是少数路径。
                    one = SegmentTimeline() if cfg.subtitle_output else None
                    if one is not None:
                        with suppress(OSError):
                            _seg_path(piece_idx).unlink(missing_ok=True)
                    await _synth_one_piece(
                        piece_idx,
                        req.pieces[k],
                        req.voice,
                        boundary_sink=one.feed_chunk if one is not None else None,
                    )
                    if one is not None:
                        _record_whole_piece_cues(piece_idx, one)
                return

            # 落片 + 记 journal（同名段文件，旧路径语义不变）
            for k, piece_idx in enumerate(req.piece_indices):
                path = _seg_path(piece_idx)
                path.write_bytes(slices[k])
                journal.record(
                    piece_idx + 1, path, req.pieces[k], **_sig_kwargs(req.voice)
                )
                piece_paths[piece_idx] = path
                if progress_handler:
                    progress_handler.on_segment_complete(success=True)

            # 片内 cue 相对本片起点（用于字幕）
            params = walked[3]
            ticks_per_frame = 10_000_000 * params.samples_per_frame // params.sample_rate
            total_ticks = len(walked[0]) * ticks_per_frame
            bounds = list(starts or [])
            bounds.append(total_ticks)
            for k, piece_idx in enumerate(req.piece_indices):
                lo, hi = int(bounds[k]), int(bounds[k + 1])
                cues = [
                    BoundaryCue(c.start_ticks - lo, min(c.end_ticks, hi) - lo, c.text)
                    for c in timeline.cues
                    if lo <= c.start_ticks < hi
                ]
                # (片内起点 tick, 片时长 tick, 相对本片的 cue)
                piece_cues[piece_idx] = (lo, max(0, hi - lo), cues)

        try:
            tasks = [
                asyncio.create_task(_run_request(order, req))
                for order, req in enumerate(plan.requests)
            ]
            if tasks:
                try:
                    _done, pending = await asyncio.wait(
                        tasks, return_when=asyncio.FIRST_EXCEPTION
                    )
                except asyncio.CancelledError:
                    for t in tasks:
                        t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise
                if pending:
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                first_error: BaseException | None = None
                for t in tasks:
                    if t.cancelled():
                        continue
                    exc = t.exception()
                    if exc is not None and first_error is None:
                        first_error = exc
                if first_error is not None:
                    raise first_error
        except Exception as e:  # noqa: BLE001
            logger.error(f"合并截断合成失败: {e}")
            journal.close()
            return ExecutionResult.fail(error=str(e), error_code=ErrorCodes.TTS_SEGMENTATION_FAILED.value)

        temp_files = [piece_paths[i] for i in sorted(piece_paths)]
        if len(temp_files) != plan.segment_count:
            missing = plan.segment_count - len(temp_files)
            journal.close()
            return ExecutionResult.fail(
                error=f"有 {missing} 个片段未产出音频",
                error_code=ErrorCodes.TTS_SEGMENTATION_FAILED.value,
            )

        journal.close()
        result = await self._finalize_merged_audio(
            output_path, cache_dir, temp_files, start_time
        )
        # 字幕必须在音频原子落盘成功之后再写：否则合成失败会留下一份与旧音频
        # 不匹配的新 srt（覆盖上一版正确的字幕），且无回滚。
        if result.success and cfg.subtitle_output:
            self._write_chapter_srt(
                output_path, plan, piece_cues, sorted(piece_paths), silence_ms
            )
        if result.success and progress_handler is not None:
            logger.info("合并截断完成: %d 段 / %d 请求", plan.segment_count, plan.request_count)
        journal.close()
        return result

    def _write_chapter_srt(
        self,
        output_path: Path,
        plan: Any,
        piece_cues: dict[int, tuple[int, int, list[Any]]],
        order: list[int],
        silence_ms: int,
    ) -> None:
        """按最终拼接时间轴落 ``.srt``（含段间静音，时间与音频一致）。

        每片的绝对起点 = 前面所有片时长之和 + 已插入的段间静音；片内每条
        boundary 相对本片起点偏移即可换算成绝对时间。
        """
        try:
            from datetime import timedelta

            from src.engines.edge_tts.srt_composer import Subtitle, compose

            cfg = self.config.tts.merge_cut
            out_dir = Path(cfg.subtitle_dir) if cfg.subtitle_dir else output_path.parent
            out_dir.mkdir(parents=True, exist_ok=True)

            spans: list[tuple[int, int, str]] = []
            cursor_ticks = 0
            for piece_idx in order:
                _rel_start, piece_ticks, cues = piece_cues.get(piece_idx, (0, 0, []))
                # cue 已是「相对本片起点」的 tick，直接叠加本片的绝对起点
                base = cursor_ticks
                for cue in cues:
                    start = max(0, base + cue.start_ticks)
                    end = max(start + 1, base + cue.end_ticks)
                    spans.append((start, end, cue.text))
                # 按真实片长推进；段间还要加上合并时插入的静音
                cursor_ticks += max(piece_ticks, 0) + silence_ms * 10_000

            # 服务端相邻 boundary 的 offset+duration 间有约 50ms 重叠：
            # 统一把上一条的结束裁剪到下一条起点，避免字幕叠字。
            for i in range(len(spans) - 1):
                start, end, text = spans[i]
                next_start = spans[i + 1][0]
                if end > next_start > start:
                    spans[i] = (start, next_start, text)

            subs = [
                Subtitle(
                    index=i,
                    start=timedelta(microseconds=start / 10),
                    end=timedelta(microseconds=end / 10),
                    content=text,
                )
                for i, (start, end, text) in enumerate(spans, start=1)
            ]

            if subs:
                srt_path = out_dir / f"{output_path.stem}.srt"
                srt_path.write_text(compose(subs), encoding="utf-8")
                logger.info("字幕已输出: %s（%d 条）", srt_path, len(subs))
        except Exception as e:  # noqa: BLE001
            # 字幕后处理失败不应让已合成的音频作废
            logger.warning("字幕输出失败（已忽略）: %s", e)


    async def _synthesize_segment(
        self,
        index: int,
        segment: str,
        *,
        cache_dir: Path,
        disable_timeout: bool,
        progress_handler: Any | None,
        journal: Any | None = None,
        boundary_sink: Any | None = None,
        voice: str | None = None,
    ) -> tuple[int, ExecutionResult]:
        temp_file = cache_dir / f"{cache_dir.name}_seg_{index:03d}.mp3"
        # 音色（多角色显式穿透优先，否则按 cast/配置解析）与合成参数构成
        # 音频指纹：仅改 tts.voice（文本与输出字节数不变）时也会判为失配，
        # 杜绝复用上一音色的段文件导致整书音色前后不一致。
        if voice and _PROSODY_SEP in voice:
            # 多角色路径传的是 prosody 键：指纹要按本次**实际**韵律算，
            # 否则「改了角色语速/音调」仍会命中旧段文件（非 cast 路径尤其明显）。
            seg_voice, seg_rate, seg_pitch, seg_volume = _split_prosody_key(
                voice, self.tts_config.rate, self.tts_config.pitch, self.tts_config.volume
            )
        else:
            seg_voice = voice or self._resolve_voice(segment)
            seg_rate, seg_pitch, seg_volume = (
                self.tts_config.rate,
                self.tts_config.pitch,
                self.tts_config.volume,
            )
        sig_kwargs = {
            "voice": seg_voice,
            "rate": seg_rate,
            "volume": seg_volume,
            "pitch": seg_pitch,
        }
        if temp_file.exists() and temp_file.stat().st_size > 0:
            if journal is not None and journal.has(index):
                # 内容寻址（journal 对该段已有记录）：文本 sha1 + 音色指纹 +
                # 字节数 O(1) 校验，免整段解码探针。分段配置、输入文本或音色
                # 变更 → 失配 → 判陈旧，走下方重新合成，杜绝「同名段文件内容
                # 已变却被复用」的错位拼接与串音。
                if journal.verify(index, temp_file, segment, **sig_kwargs):
                    logger.debug("段 %d journal 命中: %s", index, temp_file)
                    if progress_handler:
                        progress_handler.on_segment_complete(success=True)
                    return index, ExecutionResult.ok(temp_file)
                logger.info("段 %d journal 失配（文本/音色/大小已变），重新合成: %s", index, temp_file)
            else:
                # 无 journal 条目（11.x 旧缓存 / 尚未记录）：回退解码探针，
                # 保持既有 resume 复用语义不回退；成功后补登 journal，后续运行转 O(1)。
                probe = self._audio_merger._load_audio(temp_file)
                if probe is not None:
                    logger.debug("段 %d 命中缓存: %s", index, temp_file)
                    if journal is not None:
                        journal.record(index, temp_file, segment, **sig_kwargs)
                    if progress_handler:
                        progress_handler.on_segment_complete(success=True)
                    return index, ExecutionResult.ok(temp_file)
                logger.warning("段 %d 缓存文件损坏，重新合成: %s", index, temp_file)
                # 探针失败，继续走合成路径（合成会覆盖 temp_file）

        # disable_timeout=True（--one 模式）时完全禁用段级超时。
        # 在这里**先**获取 _api_semaphore，再进入计时：此前计时从调用
        # ``asyncio.wait_for`` 那刻起算，而信号量在 ``synthesize`` 内部获取，
        # 于是段数 > api_concurrency 时尾段把大量排队时间算进了超时预算 ——
        # 表现为远小于实际合成耗时的「假超时」，且失败率随文本变长而上升。
        # 信号量不可重入，故把「已持有」通过 _private 传下去让内层跳过获取。
        async with self._api_semaphore:
            # boundary_sink 仅在需要字幕/切分时传入；默认不传以保持
            # 与既有假客户端（显式签名）的兼容性。
            extra: dict[str, Any] = {"_skip_cache_store": True}
            if boundary_sink is not None:
                extra["_boundary_sink"] = boundary_sink
                extra["_no_cache"] = True
            if disable_timeout:
                result = await self.synthesize(
                    segment,
                    temp_file,
                    disable_timeout=True,
                    _skip_circuit_gate=True,
                    _voice=voice,
                    _semaphore_acquired=True,
                    **extra,
                )
            else:
                segment_timeout = self._calculate_timeout(segment)
                try:
                    result = await asyncio.wait_for(
                        self.synthesize(
                            segment,
                            temp_file,
                            disable_timeout=False,
                            _skip_circuit_gate=True,
                            _voice=voice,
                            _semaphore_acquired=True,
                            **extra,
                        ),
                        timeout=segment_timeout,
                    )
                except TimeoutError:
                    logger.warning(
                        "段 %d 合成超时 (%.0fs, 段长=%d): %s",
                        index,
                        segment_timeout,
                        len(segment),
                        temp_file,
                    )
                    if progress_handler:
                        progress_handler.on_segment_complete(
                            success=False, error=f"段级超时 ({segment_timeout:.0f}s)"
                        )
                    return index, ExecutionResult.fail(
                        error=f"段级超时 ({segment_timeout:.0f}s)",
                        error_code="SEGMENT_TIMEOUT",
                    )
        if journal is not None and result.success and temp_file.exists():
            # 合成成功后记入 journal（崩溃一致性保证：有条目 ⟹ 文件已完整落盘）
            journal.record(index, temp_file, segment, **sig_kwargs)
        if progress_handler:
            progress_handler.on_segment_complete(
                success=result.success,
                error=result.error if not result.success else None,
            )
        return index, result

    async def _finalize_merged_audio(
        self,
        output_path: Path,
        cache_dir: Path,
        temp_files: list[Path],
        start_time: float,
    ) -> ExecutionResult[Path]:
        """合并段文件、校验段数、原子落盘并清理缓存目录。"""
        silence_ms = self.tts_config.segment_silence_ms
        merged_temp = cache_dir / f"{output_path.stem}_merged.mp3"
        merge_result = await self._audio_merger.merge_async(temp_files, merged_temp, silence_ms=silence_ms, normalize=False)
        if not merge_result.success:
            return ExecutionResult.fail(
                error=f"音频合并失败: {merge_result.error}",
                error_code=ErrorCodes.TTS_SYNTHESIS_FAILED.value,
            )

        # 合并后段数校验：确保所有段都被合并，无缺失
        if merge_result.file_count != len(temp_files):
            logger.error(
                "合并段数不一致: 期望 %d 段, 实际 %d 段",
                len(temp_files),
                merge_result.file_count,
            )
            return ExecutionResult.fail(
                error=f"合并段数不一致: 期望 {len(temp_files)} 段, 实际 {merge_result.file_count} 段",
                error_code=ErrorCodes.TTS_SYNTHESIS_FAILED.value,
            )

        # 原子落盘：使用 os.replace 原子替换，避免先删后移导致的中间空窗
        try:
            os.replace(str(merged_temp), str(output_path))
            logger.info("已合并并移动到: %s", output_path)
        except OSError as e:
            logger.error("原子落盘失败 %s -> %s: %s", merged_temp, output_path, e)
            # 保留 merged_temp 供诊断，不删除
            return ExecutionResult.fail(
                error=f"原子落盘失败: {e}",
                error_code=ErrorCodes.TTS_SYNTHESIS_FAILED.value,
            )

        # 整组成功后清理本章段缓存（可关闭：批量删除在某些环境会被拦截，
        # 且保留段缓存能让断点续传/重跑免于重新合成）
        _merge_cfg = getattr(getattr(self.config, "tts", None), "merge_cut", None)
        if _merge_cfg is None or getattr(_merge_cfg, "cleanup_segment_cache", True):
            _remove_tree(cache_dir)
        else:
            logger.debug("保留段缓存目录: %s", cache_dir)

        metrics = ExecutionMetrics(
            duration=time.time() - start_time,
            bytes_processed=output_path.stat().st_size if output_path.exists() else 0,
        )
        return ExecutionResult.ok(output_path, metrics)

    async def _merge_segments(
        self,
        segments: list[str],
        output_path: Path,
        start_time: float,
        disable_timeout: bool = False,
        progress_handler: Any | None = None,
        voices: list[str] | None = None,
    ) -> ExecutionResult[Path]:
        """并发合成各分段并合并落盘，委托给 :class:`SegmentMerger`。"""
        return await self._seg_merger.merge_segments(
            segments,
            output_path,
            start_time,
            disable_timeout=disable_timeout,
            progress_handler=progress_handler,
            voices=voices,
        )

    async def _merge_segments_gated(
        self,
        segments: list[str],
        output_path: Path,
        start_time: float,
        disable_timeout: bool = False,
        progress_handler: Any | None = None,
        voices: list[str] | None = None,
    ) -> ExecutionResult[Path]:
        """文件级单次熔断 gate 的多段合成。

        相比旧的"每段各自走熔断"：整份文件只获取一次 gate（半开状态下
        也只占一个探针槽位，避免单文件的多段把 canary 配额耗光），
        内部各段通过 ``_skip_circuit_gate`` 跳过重复入闸；文件无论成功
        还是失败都只在熔断器里记一条（成功由 evaluate 校验输出有效）。
        """
        async def _run_merged() -> Path:
            result = await self._seg_merger.merge_segments(
                segments,
                output_path,
                start_time,
                disable_timeout=disable_timeout,
                progress_handler=progress_handler,
                voices=voices,
            )
            if not result.success or result.data is None:
                if result.error_code == ErrorCodes.TTS_NO_AUDIO_RECEIVED.value:
                    # 抛专用异常：熔断器对其 exclude_exceptions（不计失败），
                    # 交回上层走静默重试 / UA 轮换。
                    raise NoAudioReceivedError(result.error or "分段合成未收到音频")
                raise RuntimeError(result.error or "分段合成失败")
            return result.data

        try:
            path = await self.circuit_breaker.call(
                _run_merged,
                evaluate=lambda p: p is not None and p.exists() and p.stat().st_size > 0,
            )
        except CircuitBreakerError as e:
            remaining = self.circuit_breaker.retry_in_seconds()
            self.tts_stats.record_error(e)
            logger.warning(
                "TTS 熔断器 %s %s，约 %.0fs 后恢复探活",
                e.breaker_name or "tts",
                self.circuit_breaker.state.value,
                remaining,
            )
            return ExecutionResult.fail(
                error=f"熔断器 {e.breaker_name or 'tts'} 开启，{remaining:.0f}s 后重试",
                error_code=ErrorCodes.TTS_CIRCUIT_OPEN.value,
            )
        except (TransientError, PermanentError, QuotaError, NetworkError) as e:
            # 被 exclude_exceptions 排除（如 NoAudioReceivedError）的异常原样
            # 上抛、不计熔断失败，但需按正常错误分类返回结果。
            self.tts_stats.record_error(e)
            return self._classify_error_result(e)
        return ExecutionResult.ok(path)

    # ------------------------------------------------------------------
    # 批量与统计
    # ------------------------------------------------------------------

    async def synthesize_batch(self, tasks: list[dict[str, Any]]) -> list[ExecutionResult]:
        """批量合成"""
        semaphore = asyncio.Semaphore(self.tts_config.concurrency)

        async def run_task(task: dict[str, Any]) -> ExecutionResult:
            async with semaphore:
                return await self.synthesize_segmented(task["text"], task["output_path"])

        return await asyncio.gather(*(run_task(t) for t in tasks))

    def list_voices(
        self,
        *,
        locale: str | None = None,
        gender: str | None = None,
    ) -> list[VoiceInfo]:
        """同步列出 Edge TTS 可用语音。"""
        return asyncio.run(self._edge_client.list_voices(locale=locale, gender=gender))

    async def list_voices_async(
        self,
        *,
        locale: str | None = None,
        gender: str | None = None,
    ) -> list[VoiceInfo]:
        """异步列出 Edge TTS 可用语音。"""
        return await self._edge_client.list_voices(locale=locale, gender=gender)

    def get_stats(self) -> dict[str, Any]:
        """获取引擎统计信息"""
        # 旧实现依赖不存在的 timeout_calculator 对象字段，改为读取已存在的统计
        timeout_stats = self._client_wrapper.get_timeout_stats()
        history_stats = self._client_wrapper.get_history_stats()
        tts_stats = self.tts_stats.to_dict()
        cache_stats: dict[str, Any] = {}
        if self._cache is not None:
            try:
                cache_stats = self._cache.get_stats()
            except Exception as e:
                logger.debug(f"读取缓存统计失败: {e}")

        return {
            "voice": self.tts_config.voice,
            "concurrency": self.tts_config.concurrency,
            "retries": self.tts_config.retries,
            "timeout": self.tts_config.timeout,
            "timeout_mode": self.tts_config.timeout_mode,
            "timeout_min": self.tts_config.timeout_min,
            "timeout_max": self.tts_config.timeout_max,
            "max_segment_length": self.tts_config.max_segment_length,
            "rate_limit": self.tts_config.rate_limit,
            "tts_stats": tts_stats,
            "cache": cache_stats,
            "timeout_stats": timeout_stats,
            "history_stats": history_stats,
        }


__all__ = [
    "TTSEngine",
    "TTSEngineConfig",
    "EngineStats",
    "DEFAULT_VOICE",
    "DEFAULT_RATE",
    "DEFAULT_VOLUME",
    "build_cache_key",
]
