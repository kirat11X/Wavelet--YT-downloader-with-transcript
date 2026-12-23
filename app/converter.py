from __future__ import annotations

import logging
import mimetypes
import re
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yt_dlp
from yt_dlp.utils import DownloadError

from .config import Settings
from .schemas import AudioQuality, OutputFormat, VideoCodecPreference, VideoInfoResponse, VideoQuality
from .validation import (
    canonicalize_youtube_url,
    format_duration,
    sanitize_filename,
    sanitize_thumbnail_url,
)

logger = logging.getLogger(__name__)
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class ConversionError(RuntimeError):
    """Raised when metadata extraction or media conversion fails."""


class JobCancelledError(RuntimeError):
    """Raised cooperatively when a running conversion is cancelled."""


@dataclass(frozen=True)
class ConversionSpec:
    url: str
    output_dir: Path
    output_format: OutputFormat
    audio_quality: AudioQuality = "192"
    video_quality: VideoQuality = "1080"
    video_codec: VideoCodecPreference = "compatible"
    embed_metadata: bool = True
    start_seconds: int | None = None
    end_seconds: int | None = None


@dataclass(frozen=True)
class ConversionResult:
    video_id: str
    canonical_url: str
    title: str
    channel: str
    duration_seconds: int | None
    thumbnail_url: str | None
    file_path: Path
    filename: str
    file_size_bytes: int
    mime_type: str


@dataclass(frozen=True)
class ProgressUpdate:
    status: str
    stage_label: str
    progress: float
    speed_bps: float | None = None
    eta_seconds: int | None = None
    downloaded_bytes: int | None = None
    total_bytes: int | None = None
    title: str | None = None
    channel: str | None = None
    thumbnail_url: str | None = None
    duration_seconds: int | None = None


def quality_display_label(
    output_format: OutputFormat,
    audio_quality: AudioQuality,
    video_quality: VideoQuality,
    video_codec: VideoCodecPreference,
) -> str:
    if output_format == "mp3":
        if audio_quality == "vbr0":
            return "MP3 · VBR 0 (Archival)"
        return f"MP3 · {audio_quality} kbps"

    res = "Best Available" if video_quality == "best" else f"{video_quality}p"
    codec = "H.264" if video_codec == "compatible" else "Best Codec"
    return f"MP4 · {res} ({codec})"


def build_mp4_format_selector(video_quality: VideoQuality, video_codec: VideoCodecPreference) -> str:
    if video_quality == "best":
        if video_codec == "compatible":
            return (
                "bestvideo[ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/"
                "bestvideo[vcodec^=avc1]+bestaudio/"
                "bestvideo[ext=mp4]+bestaudio[ext=m4a]/"
                "best[ext=mp4]/best"
            )
        return "bestvideo+bestaudio/best"

    height = int(video_quality)
    if video_codec == "compatible":
        return (
            f"bestvideo[height<={height}][ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={height}][vcodec^=avc1]+bestaudio/"
            f"bestvideo[height<={height}][ext=mp4]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={height}]+bestaudio/"
            f"best[height<={height}][ext=mp4]/best[height<={height}]/best"
        )
    return f"bestvideo[height<={height}]+bestaudio/best[height<={height}]/best"


def _clean_yt_dlp_error(exc: Exception) -> str:
    raw = ANSI_ESCAPE_RE.sub("", str(exc)).strip()
    lower = raw.lower()
    if "private video" in lower:
        return "This video is private and cannot be downloaded."
    if "video unavailable" in lower or "has been removed" in lower:
        return "This video is unavailable or has been removed."
    if "sign in to confirm your age" in lower or "age-restricted" in lower:
        return "This video is age-restricted and requires YouTube sign-in."
    if "members-only" in lower or "join this channel" in lower:
        return "This video is restricted to channel members."
    if "not available in your country" in lower or "geo-restricted" in lower:
        return "This video is geo-restricted in this server's region."
    if "sign in to confirm you" in lower or "not a bot" in lower:
        return "YouTube requested bot verification for this video. Try again later or update yt-dlp."
    if "timed out" in lower or "name or service not known" in lower or "connection" in lower:
        return "Network error while contacting YouTube. Please check your connection and retry."
    if "ffmpeg" in lower:
        return "Media conversion failed inside ffmpeg. Ensure ffmpeg is installed and try another quality."
    if "403" in lower or "forbidden" in lower:
        return (
            "YouTube blocked the media download (HTTP 403 Forbidden). "
            "Try retrying, updating yt-dlp, or choosing another quality/codec."
        )
    raw = raw.removeprefix("ERROR:").strip()
    return raw[:260] if raw else "Failed to process this YouTube video."


def _format_upload_date(raw_date: str | None) -> str | None:
    if raw_date and len(raw_date) == 8 and raw_date.isdigit():
        return f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
    return raw_date


def _extract_available_heights(info: dict[str, Any]) -> list[int]:
    heights: set[int] = set()
    for fmt in info.get("formats") or []:
        vcodec = fmt.get("vcodec")
        height = fmt.get("height")
        if vcodec and vcodec != "none" and isinstance(height, int) and height >= 144:
            heights.add(height)
    return sorted(heights, reverse=True)


def _pick_thumbnail(info: dict[str, Any]) -> str | None:
    direct = sanitize_thumbnail_url(info.get("thumbnail"))
    if direct:
        return direct
    for thumb in reversed(info.get("thumbnails") or []):
        candidate = sanitize_thumbnail_url(thumb.get("url"))
        if candidate:
            return candidate
    return None


def _detect_js_runtimes() -> dict[str, dict[str, str]]:
    """Detect available JS runtimes so yt-dlp-ejs can solve YouTube n/sig challenges."""
    runtimes: dict[str, dict[str, str]] = {}
    for name in ("deno", "node", "bun"):
        found = shutil.which(name)
        if found:
            runtimes[name] = {"path": found}
    return runtimes


def _base_ydl_opts(settings: Settings, player_clients: list[str] | None = None) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "noprogress": True,
        "socket_timeout": settings.socket_timeout_seconds,
        "retries": 3,
        "fragment_retries": 3,
        "concurrent_fragment_downloads": 2,
        "cachedir": False,
        "geo_bypass": False,
    }
    js_runtimes = _detect_js_runtimes()
    if js_runtimes:
        opts["js_runtimes"] = js_runtimes
    if player_clients:
        opts["extractor_args"] = {"youtube": {"player_client": player_clients}}
    return opts


def fetch_video_info(raw_url: str, settings: Settings) -> VideoInfoResponse:
    video_id, canonical_url = canonicalize_youtube_url(raw_url)
    opts = {
        **_base_ydl_opts(settings),
        "skip_download": True,
        "extract_flat": False,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(canonical_url, download=False)
    except DownloadError as exc:
        raise ConversionError(_clean_yt_dlp_error(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.exception("Unexpected error fetching video info for %s", video_id)
        raise ConversionError(_clean_yt_dlp_error(exc)) from exc

    if not info:
        raise ConversionError("Could not read metadata for this video.")

    duration = info.get("duration")
    is_live = bool(info.get("is_live"))
    return VideoInfoResponse(
        video_id=video_id,
        canonical_url=canonical_url,
        title=info.get("title") or f"YouTube Video {video_id}",
        channel=info.get("channel") or info.get("uploader") or "Unknown channel",
        duration_seconds=int(duration) if isinstance(duration, (int, float)) else None,
        duration_label="Live" if is_live else format_duration(duration),
        thumbnail_url=_pick_thumbnail(info),
        view_count=int(info["view_count"]) if isinstance(info.get("view_count"), (int, float)) else None,
        upload_date=_format_upload_date(info.get("upload_date")),
        is_live=is_live,
        available_heights=_extract_available_heights(info),
    )


def _trim_media_file(
    source_path: Path,
    output_format: OutputFormat,
    start_seconds: int | None,
    end_seconds: int | None,
    cancel_event: threading.Event,
) -> Path:
    if start_seconds is None and end_seconds is None:
        return source_path
    if cancel_event.is_set():
        raise JobCancelledError("Conversion cancelled by user.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise ConversionError("ffmpeg is required for trimming but was not found on this server.")

    trimmed_path = source_path.with_name(f"{source_path.stem}.trimmed.{output_format}")
    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
    if start_seconds is not None:
        cmd.extend(["-ss", str(start_seconds)])
    cmd.extend(["-i", str(source_path)])
    if end_seconds is not None:
        if start_seconds is not None:
            cmd.extend(["-t", str(end_seconds - start_seconds)])
        else:
            cmd.extend(["-to", str(end_seconds)])

    if output_format == "mp3":
        cmd.extend(["-c:a", "copy", "-id3v2_version", "3"])
    else:
        cmd.extend(["-c", "copy", "-avoid_negative_ts", "make_zero", "-movflags", "+faststart"])
    cmd.append(str(trimmed_path))

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)
    if cancel_event.is_set():
        trimmed_path.unlink(missing_ok=True)
        raise JobCancelledError("Conversion cancelled by user.")
    if proc.returncode != 0 or not trimmed_path.exists() or trimmed_path.stat().st_size == 0:
        trimmed_path.unlink(missing_ok=True)
        detail = proc.stderr.strip()[:200] or "unknown ffmpeg error"
        raise ConversionError(f"Could not trim media: {detail}")

    source_path.unlink(missing_ok=True)
    return trimmed_path


def _find_output_file(output_dir: Path, extension: str) -> Path | None:
    ext = f".{extension.lstrip('.').lower()}"
    candidates = [
        p
        for p in output_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ext and not p.name.endswith(".part")
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_size)


def _cleanup_sidecar_files(output_dir: Path, keep: Path) -> None:
    for item in output_dir.iterdir():
        if item != keep and item.is_file():
            item.unlink(missing_ok=True)


def run_conversion(
    spec: ConversionSpec,
    settings: Settings,
    cancel_event: threading.Event,
    on_progress: Callable[[ProgressUpdate], None],
) -> ConversionResult:
    video_id, canonical_url = canonicalize_youtube_url(spec.url)
    spec.output_dir.mkdir(parents=True, exist_ok=True)

    if cancel_event.is_set():
        raise JobCancelledError("Conversion cancelled by user.")

    # Track ffmpeg dependency early for operations that definitely need it.
    ffmpeg_available = shutil.which("ffmpeg") is not None
    if spec.output_format == "mp3" and not ffmpeg_available:
        raise ConversionError("ffmpeg is required for MP3 conversion but is not installed on this server.")

    outtmpl = str(spec.output_dir / "source.%(ext)s")
    seen_streams: dict[str, int] = {}
    last_ratio: float = 0.0

    def _progress_hook(d: dict[str, Any]) -> None:
        nonlocal last_ratio
        if cancel_event.is_set():
            raise JobCancelledError("Conversion cancelled by user.")

        status = d.get("status")
        if status == "downloading":
            downloaded = d.get("downloaded_bytes")
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            speed = d.get("speed")
            eta = d.get("eta")

            if isinstance(downloaded, (int, float)) and isinstance(total, (int, float)) and total > 0:
                stream_name = str(d.get("filename") or "default")
                if stream_name not in seen_streams:
                    seen_streams[stream_name] = len(seen_streams)
                stream_idx = seen_streams[stream_name]
                frac = max(0.0, min(1.0, float(downloaded) / float(total)))
                if spec.output_format == "mp4":
                    # Approximate combined video + audio stream download (0 -> 86%).
                    if stream_idx == 0:
                        overall = frac * 68.0
                    else:
                        overall = 68.0 + frac * 18.0
                else:
                    overall = frac * 80.0
                last_ratio = max(last_ratio, overall)
            else:
                last_ratio = max(last_ratio, 5.0)

            on_progress(
                ProgressUpdate(
                    status="downloading",
                    stage_label="Downloading stream..." if spec.output_format == "mp3" else "Downloading video & audio...",
                    progress=round(min(86.0, last_ratio), 1),
                    speed_bps=float(speed) if isinstance(speed, (int, float)) else None,
                    eta_seconds=int(eta) if isinstance(eta, (int, float)) else None,
                    downloaded_bytes=int(downloaded) if isinstance(downloaded, (int, float)) else None,
                    total_bytes=int(total) if isinstance(total, (int, float)) else None,
                )
            )
        elif status == "finished":
            last_ratio = max(last_ratio, 86.0 if spec.output_format == "mp4" else 82.0)
            on_progress(
                ProgressUpdate(
                    status="converting",
                    stage_label="Preparing media for conversion...",
                    progress=round(last_ratio, 1),
                )
            )

    def _postprocessor_hook(d: dict[str, Any]) -> None:
        if cancel_event.is_set():
            raise JobCancelledError("Conversion cancelled by user.")
        if d.get("status") == "started":
            pp_name = str(d.get("postprocessor") or "")
            if "ExtractAudio" in pp_name:
                label, pct = "Converting audio to MP3...", 88.0
            elif "Merger" in pp_name:
                label, pct = "Merging video & audio into MP4...", 90.0
            elif "Thumbnail" in pp_name:
                label, pct = "Embedding cover artwork...", 94.0
            elif "Metadata" in pp_name:
                label, pct = "Writing ID3 / container metadata...", 96.0
            else:
                label, pct = "Finalizing file...", 95.0
            on_progress(ProgressUpdate(status="converting", stage_label=label, progress=pct))

    def _build_opts(include_thumbnail: bool, player_clients: list[str] | None = None) -> dict[str, Any]:
        opts: dict[str, Any] = {
            **_base_ydl_opts(settings, player_clients=player_clients),
            "outtmpl": outtmpl,
            "progress_hooks": [_progress_hook],
            "postprocessor_hooks": [_postprocessor_hook],
            "overwrites": True,
        }
        postprocessors: list[dict[str, Any]] = []

        if spec.output_format == "mp3":
            opts["format"] = "bestaudio/best"
            quality_val = "0" if spec.audio_quality == "vbr0" else spec.audio_quality
            postprocessors.append(
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": quality_val,
                }
            )
            if spec.embed_metadata and include_thumbnail:
                opts["writethumbnail"] = True
                postprocessors.append({"key": "FFmpegThumbnailsConvertor", "format": "jpg"})
                postprocessors.append({"key": "EmbedThumbnail", "already_have_thumbnail": False})
            if spec.embed_metadata:
                postprocessors.append({"key": "FFmpegMetadata", "add_metadata": True})
        else:
            opts["format"] = build_mp4_format_selector(spec.video_quality, spec.video_codec)
            opts["merge_output_format"] = "mp4"
            if spec.embed_metadata:
                postprocessors.append({"key": "FFmpegMetadata", "add_metadata": True})
            opts["postprocessor_args"] = {"merger": ["-movflags", "+faststart"]}

        if postprocessors:
            opts["postprocessors"] = postprocessors
        return opts

    # Check duration & live status first without downloading huge videos.
    try:
        with yt_dlp.YoutubeDL({**_base_ydl_opts(settings), "skip_download": True}) as ydl:
            meta = ydl.extract_info(canonical_url, download=False)
    except DownloadError as exc:
        raise ConversionError(_clean_yt_dlp_error(exc)) from exc

    if not meta:
        raise ConversionError("Could not read metadata for this video.")
    if meta.get("is_live"):
        raise ConversionError("Active live streams cannot be converted yet. Wait until the stream finishes.")

    duration = meta.get("duration")
    duration_seconds = int(duration) if isinstance(duration, (int, float)) else None
    if duration_seconds is not None and duration_seconds > settings.max_duration_seconds:
        max_mins = settings.max_duration_seconds // 60
        raise ConversionError(f"Video exceeds the maximum allowed duration of {max_mins} minutes.")
    if duration_seconds is not None and spec.end_seconds is not None and spec.end_seconds > duration_seconds:
        raise ConversionError(
            f"Trim end time ({format_duration(spec.end_seconds)}) exceeds video duration ({format_duration(duration_seconds)})."
        )
    if duration_seconds is not None and spec.start_seconds is not None and spec.start_seconds >= duration_seconds:
        raise ConversionError(
            f"Trim start time ({format_duration(spec.start_seconds)}) must be shorter than the video duration ({format_duration(duration_seconds)})."
        )

    title = meta.get("title") or f"YouTube Video {video_id}"
    channel = meta.get("channel") or meta.get("uploader") or "Unknown channel"
    thumbnail_url = _pick_thumbnail(meta)

    on_progress(
        ProgressUpdate(
            status="downloading",
            stage_label="Starting download...",
            progress=2.0,
            title=title,
            channel=channel,
            thumbnail_url=thumbnail_url,
            duration_seconds=duration_seconds,
        )
    )

    def _clear_partial_files() -> None:
        for item in spec.output_dir.iterdir():
            if item.is_file():
                item.unlink(missing_ok=True)

    # Try default yt-dlp clients first, then fall back cleanly if YouTube returns HTTP 403.
    client_attempts: list[list[str] | None] = [
        None,
        ["android", "web_safari", "mweb"],
        ["tv_simply", "android_vr", "ios"],
    ]
    last_error: DownloadError | None = None
    for idx, clients in enumerate(client_attempts):
        if cancel_event.is_set():
            raise JobCancelledError("Conversion cancelled by user.")
        if idx > 0:
            _clear_partial_files()
            last_ratio = 2.0
            seen_streams.clear()
            on_progress(
                ProgressUpdate(
                    status="downloading",
                    stage_label="YouTube returned 403 — retrying with alternate client...",
                    progress=2.0,
                )
            )
        try:
            with yt_dlp.YoutubeDL(_build_opts(include_thumbnail=True, player_clients=clients)) as ydl:
                ydl.download([canonical_url])
            last_error = None
            break
        except JobCancelledError:
            raise
        except DownloadError as exc:
            if cancel_event.is_set():
                raise JobCancelledError("Conversion cancelled by user.") from exc
            # Keep MP3 if only cover art embedding failed.
            if (
                spec.output_format == "mp3"
                and spec.embed_metadata
                and _find_output_file(spec.output_dir, "mp3") is not None
                and "thumbnail" in str(exc).lower()
            ):
                logger.warning("Thumbnail embed failed for %s; keeping MP3 without cover art.", video_id)
                last_error = None
                break
            err_lower = str(exc).lower()
            last_error = exc
            if ("403" in err_lower or "forbidden" in err_lower) and idx < len(client_attempts) - 1:
                logger.warning("HTTP 403 for %s on attempt %d; trying fallback player clients.", video_id, idx + 1)
                continue
            raise ConversionError(_clean_yt_dlp_error(exc)) from exc

    if last_error is not None:
        raise ConversionError(_clean_yt_dlp_error(last_error)) from last_error

    if cancel_event.is_set():
        raise JobCancelledError("Conversion cancelled by user.")

    output_file = _find_output_file(spec.output_dir, spec.output_format)
    if output_file is None:
        raise ConversionError(f"Conversion finished but no .{spec.output_format} output file was produced.")

    if spec.start_seconds is not None or spec.end_seconds is not None:
        on_progress(
            ProgressUpdate(
                status="converting",
                stage_label="Trimming to selected timestamps...",
                progress=97.0,
            )
        )
        output_file = _trim_media_file(
            output_file, spec.output_format, spec.start_seconds, spec.end_seconds, cancel_event
        )

    _cleanup_sidecar_files(spec.output_dir, keep=output_file)

    final_name = sanitize_filename(title, spec.output_format, fallback=video_id)
    final_path = spec.output_dir / f"output.{spec.output_format}"
    if output_file != final_path:
        output_file.replace(final_path)

    file_size = final_path.stat().st_size
    if file_size == 0:
        raise ConversionError("Converted output file is empty.")

    mime_type = (
        "audio/mpeg"
        if spec.output_format == "mp3"
        else "video/mp4"
    )
    guessed, _ = mimetypes.guess_type(final_name)
    if guessed and spec.output_format != "mp3":
        mime_type = guessed

    return ConversionResult(
        video_id=video_id,
        canonical_url=canonical_url,
        title=title,
        channel=channel,
        duration_seconds=duration_seconds,
        thumbnail_url=thumbnail_url,
        file_path=final_path,
        filename=final_name,
        file_size_bytes=file_size,
        mime_type=mime_type,
    )
