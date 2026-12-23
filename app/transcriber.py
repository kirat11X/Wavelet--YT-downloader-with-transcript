from __future__ import annotations

import asyncio
import gc
import logging
import mimetypes
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yt_dlp
from yt_dlp.utils import DownloadError

from .config import Settings
from .converter import (
    ConversionError,
    JobCancelledError,
    _base_ydl_opts,
    _clean_yt_dlp_error,
    _pick_thumbnail,
    _trim_media_file,
)
from .schemas import (
    ComputeType,
    CreateTranscriptionRequest,
    GpuStatusResponse,
    TranscriptionJobResponse,
    TranscriptionStatus,
    TranscriptSegment,
    TranscriptWord,
)
from .validation import canonicalize_youtube_url, format_duration, is_valid_job_id, parse_timestamp

logger = logging.getLogger(__name__)
TRANSCRIPTION_TERMINAL_STATUSES: frozenset[TranscriptionStatus] = frozenset({"completed", "failed", "cancelled"})


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _format_vtt_timestamp(seconds: float) -> str:
    return _format_srt_timestamp(seconds).replace(",", ".")


def _format_clock(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_transcript_txt(segments: list[TranscriptSegment], *, include_timestamps: bool = True) -> str:
    if not segments:
        return ""
    if not include_timestamps:
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    return "\n".join(f"[{_format_clock(seg.start)}] {seg.text.strip()}" for seg in segments if seg.text.strip())


def format_transcript_srt(segments: list[TranscriptSegment]) -> str:
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        text = seg.text.strip()
        if not text:
            continue
        blocks.append(f"{idx}\n{_format_srt_timestamp(seg.start)} --> {_format_srt_timestamp(seg.end)}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def format_transcript_vtt(segments: list[TranscriptSegment]) -> str:
    blocks: list[str] = ["WEBVTT"]
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        blocks.append(f"{_format_vtt_timestamp(seg.start)} --> {_format_vtt_timestamp(seg.end)}\n{text}")
    return "\n\n".join(blocks) + "\n"


def _is_model_cached(model_name: str) -> bool:
    """Check whether the Systran faster-whisper repo is already cached in Hugging Face hub."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = hub_dir / f"models--Systran--faster-whisper-{model_name}"
    if not repo_dir.is_dir():
        return False
    return any(repo_dir.glob("snapshots/*/model.bin"))


def _preload_nvidia_libs() -> None:
    """Preload pip-installed NVIDIA cuDNN/cuBLAS libs for ctranslate2 if present."""
    import ctypes
    import site

    candidates = (
        ("cudnn", "libcudnn.so.9"),
        ("cudnn", "libcudnn_ops.so.9"),
        ("cudnn", "libcudnn_cnn.so.9"),
        ("cublas", "libcublasLt.so.12"),
        ("cublas", "libcublas.so.12"),
    )
    roots = [Path(sp) / "nvidia" for sp in site.getsitepackages() + [site.getusersitepackages()]]
    for subdir, filename in candidates:
        for root in roots:
            so_path = root / subdir / "lib" / filename
            if so_path.is_file():
                try:
                    ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break


def _probe_cuda() -> tuple[bool, str, int | None, int | None]:
    """Return `(cuda_available, device_name, vram_total_mb, vram_free_mb)` without allocating a model."""
    try:
        import ctranslate2

        ct2_count = ctranslate2.get_cuda_device_count()
    except Exception:
        ct2_count = 0

    try:
        import torch

        if torch.cuda.is_available() and ct2_count > 0:
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            return True, props.name, total_b // (1024 * 1024), free_b // (1024 * 1024)
    except Exception:
        pass

    if ct2_count > 0:
        return True, "CUDA GPU", None, None
    return False, "CPU", None, None


class WhisperRuntime:
    """Lazy, thread-safe single-model holder for faster-whisper.

    - Allocates 0 MB VRAM at server startup.
    - Loads only when a transcription runs.
    - Unloads automatically after idle timeout or explicitly via unload_now() / server shutdown.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._model: Any = None
        self._loaded_compute_type: str | None = None
        self._loaded_device: str | None = None
        self._last_used: float = 0.0
        self._active_uses: int = 0

    def status(self) -> GpuStatusResponse:
        cuda_ok, device_name, total_mb, free_mb = _probe_cuda()
        with self._lock:
            loaded = self._model is not None
            loaded_ct = self._loaded_compute_type
        return GpuStatusResponse(
            cuda_available=cuda_ok,
            device_name=device_name,
            vram_total_mb=total_mb,
            vram_free_mb=free_mb,
            model_name=self.settings.whisper_model,
            model_cached=_is_model_cached(self.settings.whisper_model),
            model_loaded=loaded,
            loaded_compute_type=loaded_ct,
            idle_unload_seconds=self.settings.whisper_idle_unload_seconds,
        )

    def acquire_and_transcribe(
        self,
        *,
        audio_path: Path,
        language: str,
        compute_type: ComputeType,
        beam_size: int,
        vad_filter: bool,
        word_timestamps: bool,
        initial_prompt: str | None,
        cancel_event: threading.Event,
        on_stage: Callable[[TranscriptionStatus, str, float], None],
    ) -> tuple[str, float, list[TranscriptSegment], str, float]:
        """Serialize GPU access so 6 GB VRAM never holds two concurrent Whisper runs."""
        with self._inference_lock:
            if cancel_event.is_set():
                raise JobCancelledError("Transcription cancelled by user.")

            with self._lock:
                self._active_uses += 1

            try:
                model, device, used_compute = self._ensure_loaded(compute_type, on_stage)
                if cancel_event.is_set():
                    raise JobCancelledError("Transcription cancelled by user.")

                on_stage("transcribing", f"Transcribing with {self.settings.whisper_model} ({used_compute})...", 36.0)
                t0 = time.monotonic()

                transcribe_kwargs: dict[str, Any] = {
                    "beam_size": beam_size,
                    "vad_filter": vad_filter,
                    "condition_on_previous_text": False,
                    "word_timestamps": word_timestamps,
                }
                if vad_filter:
                    transcribe_kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}
                if language and language != "auto":
                    transcribe_kwargs["language"] = language
                if initial_prompt:
                    transcribe_kwargs["initial_prompt"] = initial_prompt

                raw_segments, info = model.transcribe(str(audio_path), **transcribe_kwargs)
                total_duration = float(getattr(info, "duration", 0.0) or 0.0)
                detected_lang = str(getattr(info, "language", language if language != "auto" else "en"))
                lang_prob = float(getattr(info, "language_probability", 1.0) or 0.0)

                segments: list[TranscriptSegment] = []
                for idx, seg in enumerate(raw_segments, start=1):
                    if cancel_event.is_set():
                        raise JobCancelledError("Transcription cancelled by user.")
                    text = (seg.text or "").strip()
                    if not text:
                        continue
                    words: list[TranscriptWord] = []
                    if word_timestamps and getattr(seg, "words", None):
                        for w in seg.words:
                            words.append(
                                TranscriptWord(
                                    start=round(float(w.start), 3),
                                    end=round(float(w.end), 3),
                                    word=str(w.word),
                                )
                            )
                    segments.append(
                        TranscriptSegment(
                            id=idx,
                            start=round(float(seg.start), 3),
                            end=round(float(seg.end), 3),
                            text=text,
                            words=words,
                        )
                    )
                    if total_duration > 0:
                        frac = max(0.0, min(1.0, float(seg.end) / total_duration))
                        pct = round(36.0 + frac * 62.0, 1)
                        on_stage(
                            "transcribing",
                            f"Transcribing {_format_clock(float(seg.end))} / {_format_clock(total_duration)}...",
                            pct,
                        )

                elapsed = round(max(0.01, time.monotonic() - t0), 2)
                return detected_lang, round(lang_prob, 4), segments, device, elapsed
            finally:
                with self._lock:
                    self._active_uses = max(0, self._active_uses - 1)
                    self._last_used = time.monotonic()

    def _ensure_loaded(
        self,
        requested_compute: ComputeType,
        on_stage: Callable[[TranscriptionStatus, str, float], None],
    ) -> tuple[Any, str, str]:
        cuda_ok, device_name, _total_mb, _free_mb = _probe_cuda()
        device = "cuda" if cuda_ok else "cpu"
        effective_compute: str = requested_compute if cuda_ok else "int8"

        with self._lock:
            if (
                self._model is not None
                and self._loaded_device == device
                and self._loaded_compute_type == effective_compute
            ):
                self._last_used = time.monotonic()
                return self._model, device, effective_compute

            # Unload previous precision/device before loading a new one so VRAM never spikes.
            if self._model is not None:
                self._unload_locked()

        cached = _is_model_cached(self.settings.whisper_model)
        label = (
            f"Loading {self.settings.whisper_model} ({effective_compute}) on {device_name}..."
            if cached
            else f"Downloading & loading {self.settings.whisper_model}..."
        )
        on_stage("loading_model", label, 28.0)

        if device == "cuda":
            _preload_nvidia_libs()
        from faster_whisper import WhisperModel

        model = WhisperModel(
            self.settings.whisper_model,
            device=device,
            compute_type=effective_compute,
            local_files_only=cached,
        )
        with self._lock:
            self._model = model
            self._loaded_device = device
            self._loaded_compute_type = effective_compute
            self._last_used = time.monotonic()
        return model, device, effective_compute

    def _unload_locked(self) -> bool:
        if self._model is None:
            return False
        del self._model
        self._model = None
        self._loaded_compute_type = None
        self._loaded_device = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return True

    def unload_now(self) -> bool:
        with self._lock:
            if self._active_uses > 0:
                return False
            unloaded = self._unload_locked()
        if unloaded:
            logger.info("Unloaded Whisper model from GPU/memory.")
        return unloaded

    def maybe_unload_idle(self) -> bool:
        with self._lock:
            if self._model is None or self._active_uses > 0:
                return False
            idle_for = time.monotonic() - self._last_used
            if idle_for < self.settings.whisper_idle_unload_seconds:
                return False
            unloaded = self._unload_locked()
        if unloaded:
            logger.info("Auto-unloaded idle Whisper model after %ds.", int(idle_for))
        return unloaded


def _find_audio_file(output_dir: Path) -> Path | None:
    audio_exts = {".m4a", ".webm", ".opus", ".ogg", ".mp3", ".aac", ".wav", ".flac", ".mp4"}
    candidates = [
        p
        for p in output_dir.iterdir()
        if p.is_file() and p.suffix.lower() in audio_exts and not p.name.endswith(".part")
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_size)


def download_audio_for_transcription(
    *,
    url: str,
    output_dir: Path,
    settings: Settings,
    start_seconds: int | None,
    end_seconds: int | None,
    cancel_event: threading.Event,
    on_progress: Callable[[dict[str, Any]], None],
) -> tuple[str, str, str, str, int | None, str | None, Path, str]:
    """Download native audio stream (no MP3 re-encode needed) for fast accurate transcription."""
    video_id, canonical_url = canonicalize_youtube_url(url)
    output_dir.mkdir(parents=True, exist_ok=True)

    if cancel_event.is_set():
        raise JobCancelledError("Transcription cancelled by user.")

    try:
        with yt_dlp.YoutubeDL({**_base_ydl_opts(settings), "skip_download": True}) as ydl:
            meta = ydl.extract_info(canonical_url, download=False)
    except DownloadError as exc:
        raise ConversionError(_clean_yt_dlp_error(exc)) from exc

    if not meta:
        raise ConversionError("Could not read metadata for this video.")
    if meta.get("is_live"):
        raise ConversionError("Active live streams cannot be transcribed yet. Wait until the stream finishes.")

    duration = meta.get("duration")
    duration_seconds = int(duration) if isinstance(duration, (int, float)) else None
    if duration_seconds is not None and duration_seconds > settings.max_duration_seconds:
        max_mins = settings.max_duration_seconds // 60
        raise ConversionError(f"Video exceeds the maximum allowed duration of {max_mins} minutes.")
    if duration_seconds is not None and end_seconds is not None and end_seconds > duration_seconds:
        raise ConversionError(
            f"Trim end time ({format_duration(end_seconds)}) exceeds video duration ({format_duration(duration_seconds)})."
        )
    if duration_seconds is not None and start_seconds is not None and start_seconds >= duration_seconds:
        raise ConversionError(
            f"Trim start time ({format_duration(start_seconds)}) must be shorter than the video duration ({format_duration(duration_seconds)})."
        )

    title = meta.get("title") or f"YouTube Video {video_id}"
    channel = meta.get("channel") or meta.get("uploader") or "Unknown channel"
    thumbnail_url = _pick_thumbnail(meta)

    on_progress(
        {
            "status": "downloading",
            "stage_label": "Downloading audio track...",
            "progress": 3.0,
            "title": title,
            "channel": channel,
            "thumbnail_url": thumbnail_url,
            "duration_seconds": duration_seconds,
        }
    )

    def _hook(d: dict[str, Any]) -> None:
        if cancel_event.is_set():
            raise JobCancelledError("Transcription cancelled by user.")
        if d.get("status") == "downloading":
            downloaded = d.get("downloaded_bytes")
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if isinstance(downloaded, (int, float)) and isinstance(total, (int, float)) and total > 0:
                frac = max(0.0, min(1.0, float(downloaded) / float(total)))
                on_progress(
                    {
                        "status": "downloading",
                        "stage_label": "Downloading audio track...",
                        "progress": round(3.0 + frac * 22.0, 1),
                    }
                )

    outtmpl = str(output_dir / "audio.%(ext)s")
    client_attempts: list[list[str] | None] = [
        None,
        ["android", "web_safari", "mweb"],
        ["tv_simply", "android_vr", "ios"],
    ]
    last_error: DownloadError | None = None
    for idx, clients in enumerate(client_attempts):
        if cancel_event.is_set():
            raise JobCancelledError("Transcription cancelled by user.")
        if idx > 0:
            for item in output_dir.iterdir():
                if item.is_file():
                    item.unlink(missing_ok=True)
            on_progress(
                {
                    "status": "downloading",
                    "stage_label": "Retrying audio download with alternate client...",
                    "progress": 4.0,
                }
            )
        opts: dict[str, Any] = {
            **_base_ydl_opts(settings, player_clients=clients),
            "format": "bestaudio[ext=m4a]/bestaudio/best",
            "outtmpl": outtmpl,
            "progress_hooks": [_hook],
            "overwrites": True,
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([canonical_url])
            last_error = None
            break
        except JobCancelledError:
            raise
        except DownloadError as exc:
            if cancel_event.is_set():
                raise JobCancelledError("Transcription cancelled by user.") from exc
            last_error = exc
            if ("403" in str(exc).lower() or "forbidden" in str(exc).lower()) and idx < len(client_attempts) - 1:
                continue
            raise ConversionError(_clean_yt_dlp_error(exc)) from exc

    if last_error is not None:
        raise ConversionError(_clean_yt_dlp_error(last_error)) from last_error

    audio_file = _find_audio_file(output_dir)
    if audio_file is None:
        raise ConversionError("Audio download finished but no audio file was produced.")

    if start_seconds is not None or end_seconds is not None:
        on_progress(
            {
                "status": "downloading",
                "stage_label": "Trimming audio clip...",
                "progress": 26.0,
            }
        )
        # Convert trimmed segment to compact mp3/m4a; reuse _trim_media_file for mp3/mp4 containers.
        ext_target = "mp3" if audio_file.suffix.lower() == ".mp3" else "mp4"
        if audio_file.suffix.lower() in {".webm", ".opus", ".ogg", ".flac", ".wav"}:
            # Transcode trimmed segment to clean 16kHz mono wav for fast Whisper & browser playback.
            ffmpeg_bin = shutil.which("ffmpeg")
            if not ffmpeg_bin:
                raise ConversionError("ffmpeg is required for trimming but was not found on this server.")
            import subprocess

            trimmed = output_dir / "audio.trimmed.wav"
            cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
            if start_seconds is not None:
                cmd.extend(["-ss", str(start_seconds)])
            cmd.extend(["-i", str(audio_file)])
            if end_seconds is not None:
                if start_seconds is not None:
                    cmd.extend(["-t", str(end_seconds - start_seconds)])
                else:
                    cmd.extend(["-to", str(end_seconds)])
            cmd.extend(["-ac", "1", "-ar", "16000", str(trimmed)])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)
            if proc.returncode != 0 or not trimmed.exists():
                trimmed.unlink(missing_ok=True)
                raise ConversionError(f"Could not trim audio: {proc.stderr.strip()[:200]}")
            audio_file.unlink(missing_ok=True)
            audio_file = trimmed
        else:
            audio_file = _trim_media_file(audio_file, ext_target, start_seconds, end_seconds, cancel_event)

    mime_type, _ = mimetypes.guess_type(audio_file.name)
    if not mime_type:
        mime_type = "audio/mp4" if audio_file.suffix.lower() in {".m4a", ".mp4"} else "audio/mpeg"
    return video_id, canonical_url, title, channel, duration_seconds, thumbnail_url, audio_file, mime_type


@dataclass
class TranscriptionRecord:
    id: str
    video_id: str
    canonical_url: str
    title: str
    channel: str | None
    thumbnail_url: str | None
    duration_seconds: int | None
    model_name: str
    compute_type: ComputeType
    device: str
    language_requested: str
    language_detected: str | None = None
    language_probability: float | None = None
    vad_filter: bool = True
    word_timestamps: bool = False
    start_seconds: int | None = None
    end_seconds: int | None = None
    status: TranscriptionStatus = "queued"
    stage_label: str = "Queued..."
    progress: float = 0.0
    processing_seconds: float | None = None
    full_text: str = ""
    segments: list[TranscriptSegment] = field(default_factory=list)
    audio_path: Path | None = None
    audio_mime_type: str | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=_utcnow)
    updated_at: datetime = field(default_factory=_utcnow)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_response(self, *, include_segments: bool = True) -> TranscriptionJobResponse:
        audio_url = f"/api/transcriptions/{self.id}/audio" if self.status == "completed" and self.audio_path else None
        export_urls = (
            {
                "txt": f"/api/transcriptions/{self.id}/export?format=txt",
                "srt": f"/api/transcriptions/{self.id}/export?format=srt",
                "vtt": f"/api/transcriptions/{self.id}/export?format=vtt",
                "json": f"/api/transcriptions/{self.id}/export?format=json",
            }
            if self.status == "completed"
            else {}
        )
        word_count = len(self.full_text.split()) if self.full_text else 0
        return TranscriptionJobResponse(
            id=self.id,
            video_id=self.video_id,
            canonical_url=self.canonical_url,
            title=self.title,
            channel=self.channel,
            thumbnail_url=self.thumbnail_url,
            duration_seconds=self.duration_seconds,
            model_name=self.model_name,
            compute_type=self.compute_type,
            device=self.device,
            language_requested=self.language_requested,
            language_detected=self.language_detected,
            language_probability=self.language_probability,
            vad_filter=self.vad_filter,
            word_timestamps=self.word_timestamps,
            start_seconds=self.start_seconds,
            end_seconds=self.end_seconds,
            status=self.status,
            stage_label=self.stage_label,
            progress=self.progress,
            processing_seconds=self.processing_seconds,
            word_count=word_count,
            segment_count=len(self.segments),
            full_text=self.full_text if include_segments else "",
            segments=self.segments if include_segments else [],
            audio_url=audio_url,
            export_urls=export_urls,
            error=self.error,
            created_at=self.created_at,
            updated_at=self.updated_at,
        )


class TranscriptionCapacityError(RuntimeError):
    """Raised when too many transcription jobs are queued or running."""


class TranscriptionManager:
    def __init__(
        self,
        settings: Settings,
        runtime: WhisperRuntime | None = None,
        downloader: Any = download_audio_for_transcription,
    ) -> None:
        self.settings = settings
        self.runtime = runtime or WhisperRuntime(settings)
        self._downloader = downloader
        self._base_dir = (settings.download_dir / "transcriptions").resolve()
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._jobs: dict[str, TranscriptionRecord] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[TranscriptionJobResponse]]]] = {}
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="yt-asr")
        self._maintenance_task: asyncio.Task[None] | None = None

    def start_background_tasks(self) -> None:
        if self._maintenance_task is None or self._maintenance_task.done():
            self._maintenance_task = asyncio.create_task(self._maintenance_loop(), name="yt-asr-maintenance")

    async def shutdown(self) -> None:
        if self._maintenance_task and not self._maintenance_task.done():
            self._maintenance_task.cancel()
            try:
                await self._maintenance_task
            except asyncio.CancelledError:
                pass
        with self._lock:
            for record in self._jobs.values():
                if record.status not in TRANSCRIPTION_TERMINAL_STATUSES:
                    record.cancel_event.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self.runtime.unload_now()

    def count_active(self) -> int:
        with self._lock:
            return sum(1 for r in self._jobs.values() if r.status not in TRANSCRIPTION_TERMINAL_STATUSES)

    def gpu_status(self) -> GpuStatusResponse:
        return self.runtime.status()

    def unload_model(self) -> tuple[bool, GpuStatusResponse]:
        unloaded = self.runtime.unload_now()
        return unloaded, self.runtime.status()

    def list_jobs(self, *, include_segments: bool = False) -> list[TranscriptionJobResponse]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda r: r.created_at, reverse=True)
            return [r.to_response(include_segments=include_segments) for r in ordered]

    def get_job(self, job_id: str) -> TranscriptionJobResponse | None:
        if not is_valid_job_id(job_id):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            return record.to_response(include_segments=True) if record else None

    def get_audio_file(self, job_id: str) -> tuple[Path, str] | None:
        if not is_valid_job_id(job_id):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            if not record or record.status != "completed" or not record.audio_path:
                return None
            resolved = record.audio_path.resolve()
            if not resolved.is_relative_to(self._base_dir) or not resolved.is_file():
                return None
            return resolved, record.audio_mime_type or "audio/mp4"

    def create_job(self, request: CreateTranscriptionRequest) -> TranscriptionJobResponse:
        video_id, canonical_url = canonicalize_youtube_url(request.url)
        start_seconds = parse_timestamp(request.start_time)
        end_seconds = parse_timestamp(request.end_time)

        with self._lock:
            active = sum(1 for r in self._jobs.values() if r.status not in TRANSCRIPTION_TERMINAL_STATUSES)
            if active >= self.settings.transcription_max_active:
                raise TranscriptionCapacityError(
                    f"Transcription queue is full ({self.settings.transcription_max_active} active jobs)."
                )
            job_id = str(uuid.uuid4())
            record = TranscriptionRecord(
                id=job_id,
                video_id=video_id,
                canonical_url=canonical_url,
                title=f"YouTube Video ({video_id})",
                channel=None,
                thumbnail_url=None,
                duration_seconds=None,
                model_name=self.settings.whisper_model,
                compute_type=request.compute_type,
                device="cuda" if _probe_cuda()[0] else "cpu",
                language_requested=request.language,
                vad_filter=request.vad_filter,
                word_timestamps=request.word_timestamps,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                status="queued",
                stage_label="Queued for transcription...",
                progress=0.0,
            )
            self._jobs[job_id] = record
            snapshot = record.to_response(include_segments=False)

        job_dir = (self._base_dir / job_id).resolve()
        self._executor.submit(
            self._execute_job,
            job_id,
            canonical_url,
            job_dir,
            request,
            start_seconds,
            end_seconds,
            record.cancel_event,
        )
        return snapshot

    def cancel_job(self, job_id: str) -> TranscriptionJobResponse | None:
        if not is_valid_job_id(job_id):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            if not record:
                return None
            if record.status in TRANSCRIPTION_TERMINAL_STATUSES:
                return record.to_response(include_segments=True)
            record.cancel_event.set()
            record.status = "cancelled"
            record.stage_label = "Cancelled"
            record.error = None
            record.updated_at = _utcnow()
            snapshot = record.to_response(include_segments=False)
        self._remove_job_dir(job_id)
        self._publish(job_id, snapshot)
        return snapshot

    def delete_job(self, job_id: str) -> bool:
        if not is_valid_job_id(job_id):
            return False
        with self._lock:
            record = self._jobs.pop(job_id, None)
            if not record:
                return False
            record.cancel_event.set()
            self._subscribers.pop(job_id, None)
        self._remove_job_dir(job_id)
        return True

    def subscribe_with_snapshot(
        self, job_id: str, loop: asyncio.AbstractEventLoop
    ) -> tuple[TranscriptionJobResponse, asyncio.Queue[TranscriptionJobResponse]] | None:
        if not is_valid_job_id(job_id):
            return None
        queue: asyncio.Queue[TranscriptionJobResponse] = asyncio.Queue(maxsize=64)
        with self._lock:
            record = self._jobs.get(job_id)
            if not record:
                return None
            self._subscribers.setdefault(job_id, []).append((loop, queue))
            snapshot = record.to_response(include_segments=(record.status == "completed"))
        return snapshot, queue

    def unsubscribe(self, job_id: str, queue: asyncio.Queue[TranscriptionJobResponse]) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id)
            if not subs:
                return
            self._subscribers[job_id] = [(lp, q) for lp, q in subs if q is not queue]
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)

    def cleanup_expired_jobs(self) -> int:
        now = _utcnow()
        expired: list[str] = []
        with self._lock:
            for job_id, record in self._jobs.items():
                age = (now - record.updated_at).total_seconds()
                if record.status in TRANSCRIPTION_TERMINAL_STATUSES and age >= self.settings.job_ttl_seconds:
                    expired.append(job_id)
            for job_id in expired:
                self._jobs.pop(job_id, None)
                self._subscribers.pop(job_id, None)
        for job_id in expired:
            self._remove_job_dir(job_id)
        return len(expired)

    async def _maintenance_loop(self) -> None:
        while True:
            await asyncio.sleep(30)
            self.runtime.maybe_unload_idle()
            self.cleanup_expired_jobs()

    def _remove_job_dir(self, job_id: str) -> None:
        if not is_valid_job_id(job_id):
            return
        job_dir = (self._base_dir / job_id).resolve()
        if job_dir.is_relative_to(self._base_dir) and job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)

    def _publish(self, job_id: str, snapshot: TranscriptionJobResponse) -> None:
        with self._lock:
            subscribers = list(self._subscribers.get(job_id, []))
        for loop, queue in subscribers:
            def _push(q: asyncio.Queue[TranscriptionJobResponse] = queue, item: TranscriptionJobResponse = snapshot) -> None:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(item)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_push)
            except RuntimeError:
                continue

    def _execute_job(
        self,
        job_id: str,
        canonical_url: str,
        job_dir: Path,
        request: CreateTranscriptionRequest,
        start_seconds: int | None,
        end_seconds: int | None,
        cancel_event: threading.Event,
    ) -> None:
        def _update_stage(status_val: TranscriptionStatus, label: str, progress: float) -> None:
            with self._lock:
                record = self._jobs.get(job_id)
                if not record or record.status == "cancelled":
                    return
                record.status = status_val
                record.stage_label = label
                record.progress = progress
                record.updated_at = _utcnow()
                snap = record.to_response(include_segments=False)
            self._publish(job_id, snap)

        def _on_download_progress(data: dict[str, Any]) -> None:
            with self._lock:
                record = self._jobs.get(job_id)
                if not record or record.status == "cancelled":
                    return
                if data.get("title"):
                    record.title = data["title"]
                if data.get("channel"):
                    record.channel = data["channel"]
                if data.get("thumbnail_url"):
                    record.thumbnail_url = data["thumbnail_url"]
                if data.get("duration_seconds") is not None:
                    record.duration_seconds = data["duration_seconds"]
                record.status = data.get("status", record.status)
                record.stage_label = data.get("stage_label", record.stage_label)
                record.progress = float(data.get("progress", record.progress))
                record.updated_at = _utcnow()
                snap = record.to_response(include_segments=False)
            self._publish(job_id, snap)

        if cancel_event.is_set():
            self._remove_job_dir(job_id)
            return

        try:
            video_id, canon_url, title, channel, duration_s, thumb, audio_path, mime = self._downloader(
                url=canonical_url,
                output_dir=job_dir,
                settings=self.settings,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                cancel_event=cancel_event,
                on_progress=_on_download_progress,
            )
            if cancel_event.is_set():
                raise JobCancelledError("Transcription cancelled by user.")

            detected_lang, lang_prob, segments, device, elapsed = self.runtime.acquire_and_transcribe(
                audio_path=audio_path,
                language=request.language,
                compute_type=request.compute_type,
                beam_size=request.beam_size,
                vad_filter=request.vad_filter,
                word_timestamps=request.word_timestamps,
                initial_prompt=request.initial_prompt,
                cancel_event=cancel_event,
                on_stage=_update_stage,
            )
        except JobCancelledError:
            self._remove_job_dir(job_id)
            with self._lock:
                record = self._jobs.get(job_id)
                if not record:
                    return
                record.status = "cancelled"
                record.stage_label = "Cancelled"
                record.updated_at = _utcnow()
                snap = record.to_response(include_segments=False)
            self._publish(job_id, snap)
            return
        except ConversionError as exc:
            self._remove_job_dir(job_id)
            with self._lock:
                record = self._jobs.get(job_id)
                if not record or record.status == "cancelled":
                    return
                record.status = "failed"
                record.stage_label = "Failed"
                record.error = str(exc)
                record.updated_at = _utcnow()
                snap = record.to_response(include_segments=False)
            self._publish(job_id, snap)
            return
        except Exception as exc:
            logger.exception("Unhandled error during transcription job %s", job_id)
            self._remove_job_dir(job_id)
            with self._lock:
                record = self._jobs.get(job_id)
                if not record or record.status == "cancelled":
                    return
                record.status = "failed"
                record.stage_label = "Failed"
                record.error = f"Transcription error: {str(exc)[:220]}"
                record.updated_at = _utcnow()
                snap = record.to_response(include_segments=False)
            self._publish(job_id, snap)
            return

        if cancel_event.is_set():
            self._remove_job_dir(job_id)
            return

        full_text = format_transcript_txt(segments, include_timestamps=False)
        with self._lock:
            record = self._jobs.get(job_id)
            if not record or record.status == "cancelled":
                self._remove_job_dir(job_id)
                return
            record.video_id = video_id
            record.canonical_url = canon_url
            record.title = title
            record.channel = channel
            record.thumbnail_url = thumb
            record.duration_seconds = duration_s
            record.device = device
            record.language_detected = detected_lang
            record.language_probability = lang_prob
            record.processing_seconds = elapsed
            record.full_text = full_text
            record.segments = segments
            record.audio_path = audio_path
            record.audio_mime_type = mime
            record.status = "completed"
            record.stage_label = f"Transcribed in {elapsed:.1f}s"
            record.progress = 100.0
            record.error = None
            record.updated_at = _utcnow()
            snap = record.to_response(include_segments=True)
        self._publish(job_id, snap)
