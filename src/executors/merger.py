"""音频合并执行器

支持合并多个音频文件，支持不同格式混合输入。
"""

import asyncio
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PYDUB_AVAILABLE = False
try:
    from pydub import AudioSegment
    from pydub.exceptions import CouldntDecodeError

    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False
    AudioSegment = None

    class CouldntDecodeError(Exception):  # type: ignore[no-redef]
        """pydub 未安装时的占位异常类，仅用于类型一致性。"""


@dataclass
class MergeResult:
    """合并结果"""

    success: bool
    output_path: Path | None = None
    error: str | None = None
    duration_seconds: float = 0.0
    file_count: int = 0
    failed_files: list[tuple[Path, str]] = field(default_factory=list)


class AudioMerger:
    """音频文件合并器"""

    def __init__(self, silence_ms: int = 500, bitrate: str = "48k"):
        """初始化合并器

        Args:
            silence_ms: 音频片段之间的静音间隔（毫秒）
            bitrate: 输出 MP3 比特率，默认 "48k" 与 Edge TTS 源保持一致
        """
        self._silence_ms = silence_ms
        self._bitrate = bitrate
        if not PYDUB_AVAILABLE:
            logger.info(
                "pydub 未安装：同参数 MP3 仍可用零解码帧拼接；解码合并（混格式/归一化）需 pip install pydub + ffmpeg"
            )

    def merge(
        self,
        audio_files: list[Path],
        output_path: Path,
        silence_ms: int | None = None,
        normalize: bool = True,
        bitrate: str | None = None,
    ) -> MergeResult:
        """合并多个音频文件

        Args:
            audio_files: 音频文件路径列表
            output_path: 输出文件路径
            silence_ms: 静音间隔（毫秒）
            normalize: 是否归一化音量
            bitrate: 输出 MP3 比特率，默认使用构造时指定的 "48k"

        Returns:
            MergeResult 对象
        """
        silence = silence_ms if silence_ms is not None else self._silence_ms

        if not audio_files:
            return MergeResult(success=False, error="没有音频文件需要合并")

        valid_files = [f for f in audio_files if f.exists() and f.stat().st_size > 0]
        if not valid_files:
            return MergeResult(success=False, error="没有有效的音频文件")

        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # 零解码快路径优先（无需 pydub）：同构 mp3 直拼 / 单 mp3 拷贝
            if len(valid_files) == 1:
                if valid_files[0].suffix.lower() == ".mp3":
                    return self._merge_single(valid_files[0], output_path)
            elif not normalize:
                fast = self._try_fast_concat(valid_files, output_path, silence)
                if fast is not None:
                    return fast

            if not PYDUB_AVAILABLE:
                return MergeResult(
                    success=False,
                    error="pydub 未安装，无法解码合并（pip install pydub + ffmpeg，或保证全部输入为同参数 MP3）",
                )

            if len(valid_files) == 1:
                return self._merge_single(valid_files[0], output_path)
            return self._merge_multi(valid_files, output_path, silence, normalize, bitrate)

        except Exception as e:
            logger.error(f"合并音频失败: {e}")
            return MergeResult(success=False, error=str(e))

    def _try_fast_concat(self, valid_files: list[Path], output_path: Path, silence: int) -> MergeResult | None:
        """12.x W2-D：同参数纯 MP3 走零解码帧拼接（O(N) 字节拷贝）。

        不适用（格式混杂/参数不一致/拼接器不可用）返回 None，调用方回退
        pydub 解码合并——语义与产物完全兼容。
        """
        if self._get_format_from_extension(output_path.suffix) != "mp3":
            return None
        if any(f.suffix.lower() != ".mp3" for f in valid_files):
            return None
        try:
            from ..audio.mp3_concat import concat_mp3_files
        except ImportError:  # pragma: no cover
            return None

        result = concat_mp3_files(valid_files, output_path, silence_ms=silence)
        if not result.success:
            if result.degraded_reason:
                logger.debug("帧拼接回退 pydub: %s", result.degraded_reason)
            else:
                return MergeResult(success=False, error=result.error or "帧拼接失败")
            return None
        return MergeResult(
            success=True,
            output_path=output_path,
            duration_seconds=result.duration_seconds,
            file_count=result.file_count,
        )

    def _merge_single(self, audio_path: Path, output_path: Path) -> MergeResult:
        duration = -1.0
        if audio_path.suffix.lower() == ".mp3":
            try:
                from ..audio.mp3_probe import probe_mp3

                probe = probe_mp3(audio_path)
            except ImportError:  # pragma: no cover
                probe = None
            if probe is not None:
                duration = probe.duration_ms / 1000.0
        if duration < 0:
            audio = self._load_audio(audio_path)
            if audio is None:
                return MergeResult(
                    success=False,
                    error=f"音频文件无法解码: {audio_path}",
                    failed_files=[(audio_path, "无法解码")],
                )
            duration = len(audio) / 1000.0
        shutil.copy(audio_path, output_path)
        return MergeResult(
            success=True,
            output_path=output_path,
            duration_seconds=duration,
            file_count=1,
        )

    def _merge_multi(
        self,
        valid_files: list[Path],
        output_path: Path,
        silence: int,
        normalize: bool,
        bitrate: str | None,
    ) -> MergeResult:
        """pydub 解码合并回退路径（混格式/VBR/归一化场景）。

        旧实现逐段 ``combined += audio``：pydub 的 ``__add__`` 每次把已累积
        的整段 PCM 与下一段重新拷贝构造新对象，累计 O(N²) 字节拷贝（60 段
        实测 ~25 s）。现改为：先加载全部段并统一到目标参数（与 pydub
        ``_sync`` 相同的取最大值语义），再一次性 ``b"".join`` 拼接（O(N)）；
        段间静音直接按目标帧率/声道/采样宽度生成零字节。
        """
        loaded: list[Any] = []
        for audio_path in valid_files:
            try:
                audio = self._load_audio(audio_path)
            except Exception as e:
                logger.warning(f"加载音频文件失败 {audio_path}: {e}")
                return MergeResult(
                    success=False,
                    error=f"音频文件加载失败: {audio_path} ({e})",
                    failed_files=[(audio_path, str(e))],
                )

            if audio is None:
                logger.warning(f"音频文件无法解码: {audio_path}")
                return MergeResult(
                    success=False,
                    error=f"音频文件无法解码: {audio_path}",
                    failed_files=[(audio_path, "无法解码")],
                )

            if normalize:
                audio = self._normalize_volume(audio)
            loaded.append(audio)

        if not loaded:
            return MergeResult(success=False, error="合并后音频为空")

        # 测试/非标准对象（无 pydub 元数据属性）走原逐段 += 路径保持兼容
        required_attrs = ("channels", "frame_rate", "sample_width", "raw_data", "_spawn")
        if not all(all(hasattr(a, attr) for attr in required_attrs) for a in loaded):
            return self._merge_multi_sequential(loaded, output_path, silence, bitrate)

        # 目标参数：与 pydub ``AudioSegment._sync`` 一致，取所有段的最大值
        target_channels = max(a.channels for a in loaded)
        target_rate = max(a.frame_rate for a in loaded)
        target_width = max(a.sample_width for a in loaded)
        frame_bytes = target_channels * target_width

        raw_parts: list[bytes] = []
        silence_raw = b""
        if silence > 0:
            silence_frames = int(target_rate * (silence / 1000.0))
            silence_raw = b"\x00" * (silence_frames * frame_bytes)

        for idx, audio in enumerate(loaded):
            if idx > 0 and silence_raw:
                raw_parts.append(silence_raw)
            if (audio.channels, audio.frame_rate, audio.sample_width) != (
                target_channels,
                target_rate,
                target_width,
            ):
                audio = (
                    audio.set_channels(target_channels)
                    .set_frame_rate(target_rate)
                    .set_sample_width(target_width)
                )
            raw_parts.append(audio.raw_data)

        combined_data = b"".join(raw_parts)
        if not combined_data:
            return MergeResult(success=False, error="合并后音频为空")

        combined = loaded[0]._spawn(
            combined_data,
            overrides={
                "channels": target_channels,
                "frame_rate": target_rate,
                "sample_width": target_width,
                "frame_width": frame_bytes,
            },
        )

        output_format = self._get_format_from_extension(output_path.suffix)
        export_kwargs: dict[str, Any] = {"format": output_format}
        if output_format == "mp3":
            export_kwargs["bitrate"] = bitrate or self._bitrate
        combined.export(str(output_path), **export_kwargs)

        duration = len(combined) / 1000.0
        logger.info(f"音频合并完成: {output_path} ({len(loaded)} 个文件)")

        return MergeResult(
            success=True,
            output_path=output_path,
            duration_seconds=duration,
            file_count=len(loaded),
        )

    def _merge_multi_sequential(
        self,
        loaded: list[Any],
        output_path: Path,
        silence: int,
        bitrate: str | None,
    ) -> MergeResult:
        """兼容回退：使用 ``+=`` 经典路径（仅用于缺少 pydub 元数据的替身对象）。"""
        combined = AudioSegment.silent(duration=0)
        for audio in loaded:
            if len(combined) > 0:
                combined += AudioSegment.silent(duration=silence)
            combined += audio

        if len(combined) == 0:
            return MergeResult(success=False, error="合并后音频为空")

        output_format = self._get_format_from_extension(output_path.suffix)
        export_kwargs: dict[str, Any] = {"format": output_format}
        if output_format == "mp3":
            export_kwargs["bitrate"] = bitrate or self._bitrate
        combined.export(str(output_path), **export_kwargs)

        duration = len(combined) / 1000.0
        logger.info(f"音频合并完成: {output_path} ({len(loaded)} 个文件)")
        return MergeResult(
            success=True,
            output_path=output_path,
            duration_seconds=duration,
            file_count=len(loaded),
        )

    async def merge_async(
        self,
        audio_files: list[Path],
        output_path: Path,
        silence_ms: int | None = None,
        normalize: bool = True,
        bitrate: str | None = None,
    ) -> MergeResult:
        """异步合并音频文件"""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            self.merge,
            audio_files,
            output_path,
            silence_ms,
            normalize,
            bitrate,
        )

    def _load_audio(self, audio_path: Path):
        """加载音频文件"""
        try:
            suffix = audio_path.suffix.lower()
            if suffix == ".mp3":
                return AudioSegment.from_mp3(str(audio_path))
            elif suffix == ".wav":
                return AudioSegment.from_wav(str(audio_path))
            elif suffix in [".ogg", ".oga"]:
                return AudioSegment.from_ogg(str(audio_path))
            elif suffix in [".aac", ".m4a"]:
                return AudioSegment.from_file(str(audio_path), "aac")
            else:
                return AudioSegment.from_file(str(audio_path))
        except CouldntDecodeError as e:
            logger.warning(f"无法解码音频文件 {audio_path}: {e}")
        except Exception as e:
            logger.warning(f"加载音频文件失败 {audio_path}: {e}")
        return None

    def _normalize_volume(self, audio: AudioSegment) -> AudioSegment:
        """归一化音量"""
        change_in_db = -audio.max_dBFS
        return audio.apply_gain(change_in_db)

    def _get_duration(self, audio_path: Path) -> float:
        """获取音频时长（mp3 用零解码帧探测，失败回退 pydub 解码）"""
        if audio_path.suffix.lower() == ".mp3":
            try:
                from ..audio.mp3_probe import probe_mp3

                probe = probe_mp3(audio_path)
                if probe is not None:
                    return probe.duration_ms / 1000.0
            except ImportError:  # pragma: no cover
                pass
        audio = self._load_audio(audio_path)
        if audio is None:
            return 0.0
        return len(audio) / 1000.0

    def _get_format_from_extension(self, extension: str) -> str:
        """从扩展名获取格式"""
        ext_map = {
            ".mp3": "mp3",
            ".wav": "wav",
            ".ogg": "ogg",
            ".oga": "ogg",
            ".aac": "aac",
            ".m4a": "m4a",
        }
        return ext_map.get(extension.lower(), "mp3")

    def get_info(self, audio_path: Path) -> dict:
        """获取音频文件信息"""
        audio = self._load_audio(audio_path)
        if audio is None:
            return {
                "path": str(audio_path),
                "exists": audio_path.exists(),
                "valid": False,
                "error": "无法加载音频文件",
            }

        return {
            "path": str(audio_path),
            "exists": True,
            "valid": True,
            "duration_seconds": len(audio) / 1000.0,
            "channels": audio.channels,
            "sample_width": audio.sample_width,
            "frame_rate": audio.frame_rate,
            "max_dBFS": audio.max_dBFS,
        }


def merge_audio_files(
    audio_files: list[Path],
    output_path: Path,
    silence_ms: int | None = None,
    bitrate: str | None = None,
) -> MergeResult:
    """便捷函数：合并音频文件（章节级）。

    Args:
        audio_files: 音频文件路径列表
        output_path: 输出文件路径
        silence_ms: 静音间隔（毫秒）；缺省读 ``config.output.silence_between_chapters_ms``
        bitrate: 输出 MP3 比特率；缺省读 ``config.tts.segment_bitrate``

    Returns:
        MergeResult 对象
    """
    if silence_ms is None or bitrate is None:
        try:
            from src.config import get_default_manager

            cfg = get_default_manager().get_config()
            if silence_ms is None:
                silence_ms = int(cfg.output.silence_between_chapters_ms)
            if bitrate is None:
                bitrate = str(cfg.tts.segment_bitrate)
        except Exception:
            if silence_ms is None:
                silence_ms = 500
            if bitrate is None:
                bitrate = "48k"
    merger = AudioMerger(silence_ms=silence_ms, bitrate=bitrate)
    return merger.merge(audio_files, output_path)
