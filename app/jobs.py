from __future__ import annotations

import asyncio
import logging
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings
from .converter import (
    ConversionError,
    ConversionSpec,
    JobCancelledError,
    ProgressUpdate,
    quality_display_label,
    run_conversion,
)
from .schemas import CreateJobRequest, JobResponse, JobStatus, OutputFormat
from .validation import canonicalize_youtube_url, is_valid_job_id, parse_timestamp

logger = logging.getLogger(__name__)
TERMINAL_STATUSES: frozenset[JobStatus] = frozenset({"completed", "failed", "cancelled"})


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class JobRecord:
    id: str
    video_id: str
    canonical_url: str
    title: str
    channel: str | None
    thumbnail_url: str | None
    duration_seconds: int | None
    format: OutputFormat
    quality_label: str
    embed_metadata: bool
    start_seconds: int | None
    end_seconds: int | None
    status: JobStatus
    stage_label: str
    progress: float = 0.0
    speed_bps: float | None = None
    eta_seconds: int | None = None
    downloaded_bytes: int | None = None
    total_bytes: int | None = None
    file_path: Path | None = None
    filename: str | None = None
    file_size_bytes: int | None = None
    mime_type: str | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=_utcnow)
    updated_at: datetime = field(default_factory=_utcnow)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_response(self) -> JobResponse:
        download_url = f"/api/jobs/{self.id}/file" if self.status == "completed" and self.file_path else None
        preview_url = f"/api/jobs/{self.id}/file?inline=1" if self.status == "completed" and self.file_path else None
        return JobResponse(
            id=self.id,
            video_id=self.video_id,
            canonical_url=self.canonical_url,
            title=self.title,
            channel=self.channel,
            thumbnail_url=self.thumbnail_url,
            duration_seconds=self.duration_seconds,
            format=self.format,
            quality_label=self.quality_label,
            embed_metadata=self.embed_metadata,
            start_seconds=self.start_seconds,
            end_seconds=self.end_seconds,
            status=self.status,
            stage_label=self.stage_label,
            progress=self.progress,
            speed_bps=self.speed_bps,
            eta_seconds=self.eta_seconds,
            downloaded_bytes=self.downloaded_bytes,
            total_bytes=self.total_bytes,
            filename=self.filename,
            file_size_bytes=self.file_size_bytes,
            mime_type=self.mime_type,
            error=self.error,
            download_url=download_url,
            preview_url=preview_url,
            created_at=self.created_at,
            updated_at=self.updated_at,
        )


class JobCapacityError(RuntimeError):
    """Raised when too many conversions are queued or running."""


class JobManager:
    def __init__(self, settings: Settings, runner: Any = run_conversion) -> None:
        self.settings = settings
        self._runner = runner
        self._lock = threading.RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[JobResponse]]]] = {}
        self._executor = ThreadPoolExecutor(max_workers=settings.max_workers, thread_name_prefix="yt-conv")
        self._cleanup_task: asyncio.Task[None] | None = None

    def start_background_tasks(self) -> None:
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._cleanup_loop(), name="yt-converter-cleanup")

    async def shutdown(self) -> None:
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        with self._lock:
            for record in self._jobs.values():
                if record.status not in TERMINAL_STATUSES:
                    record.cancel_event.set()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def count_active(self) -> int:
        with self._lock:
            return sum(1 for r in self._jobs.values() if r.status not in TERMINAL_STATUSES)

    def count_total(self) -> int:
        with self._lock:
            return len(self._jobs)

    def list_jobs(self) -> list[JobResponse]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda r: r.created_at, reverse=True)
            return [r.to_response() for r in ordered]

    def get_job(self, job_id: str) -> JobResponse | None:
        if not is_valid_job_id(job_id):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            return record.to_response() if record else None

    def get_completed_file(self, job_id: str) -> tuple[Path, str, str] | None:
        if not is_valid_job_id(job_id):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            if not record or record.status != "completed" or not record.file_path or not record.filename:
                return None
            resolved = record.file_path.resolve()
            if not resolved.is_relative_to(self.settings.download_dir) or not resolved.is_file():
                return None
            return resolved, record.filename, record.mime_type or "application/octet-stream"

    def create_job(
        self,
        request: CreateJobRequest,
        *,
        initial_title: str | None = None,
        initial_channel: str | None = None,
        initial_thumbnail_url: str | None = None,
        initial_duration_seconds: int | None = None,
    ) -> JobResponse:
        video_id, canonical_url = canonicalize_youtube_url(request.url)
        start_seconds = parse_timestamp(request.start_time)
        end_seconds = parse_timestamp(request.end_time)

        with self._lock:
            active = sum(1 for r in self._jobs.values() if r.status not in TERMINAL_STATUSES)
            if active >= self.settings.max_active_jobs:
                raise JobCapacityError(
                    f"Queue is full ({self.settings.max_active_jobs} active jobs). Wait for one to finish."
                )

            job_id = str(uuid.uuid4())
            quality_label = quality_display_label(
                request.format, request.audio_quality, request.video_quality, request.video_codec
            )
            record = JobRecord(
                id=job_id,
                video_id=video_id,
                canonical_url=canonical_url,
                title=initial_title or f"YouTube Video ({video_id})",
                channel=initial_channel,
                thumbnail_url=initial_thumbnail_url,
                duration_seconds=initial_duration_seconds,
                format=request.format,
                quality_label=quality_label,
                embed_metadata=request.embed_metadata,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                status="queued",
                stage_label="Queued...",
                progress=0.0,
            )
            self._jobs[job_id] = record
            snapshot = record.to_response()

        job_dir = (self.settings.download_dir / job_id).resolve()
        spec = ConversionSpec(
            url=canonical_url,
            output_dir=job_dir,
            output_format=request.format,
            audio_quality=request.audio_quality,
            video_quality=request.video_quality,
            video_codec=request.video_codec,
            embed_metadata=request.embed_metadata,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )
        self._executor.submit(self._execute_job, job_id, spec, record.cancel_event)
        return snapshot

    def cancel_job(self, job_id: str) -> JobResponse | None:
        if not is_valid_job_id(job_id):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            if not record:
                return None
            if record.status in TERMINAL_STATUSES:
                return record.to_response()
            record.cancel_event.set()
            record.status = "cancelled"
            record.stage_label = "Cancelled"
            record.speed_bps = None
            record.eta_seconds = None
            record.error = None
            record.updated_at = _utcnow()
            snapshot = record.to_response()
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
    ) -> tuple[JobResponse, asyncio.Queue[JobResponse]] | None:
        if not is_valid_job_id(job_id):
            return None
        queue: asyncio.Queue[JobResponse] = asyncio.Queue(maxsize=64)
        with self._lock:
            record = self._jobs.get(job_id)
            if not record:
                return None
            self._subscribers.setdefault(job_id, []).append((loop, queue))
            snapshot = record.to_response()
        return snapshot, queue

    def unsubscribe(self, job_id: str, queue: asyncio.Queue[JobResponse]) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id)
            if not subs:
                return
            self._subscribers[job_id] = [(lp, q) for lp, q in subs if q is not queue]
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)

    def cleanup_expired_jobs(self) -> int:
        now = _utcnow()
        removed = 0
        expired_ids: list[str] = []
        with self._lock:
            for job_id, record in self._jobs.items():
                age = (now - record.updated_at).total_seconds()
                if record.status in TERMINAL_STATUSES and age >= self.settings.job_ttl_seconds:
                    expired_ids.append(job_id)
            for job_id in expired_ids:
                self._jobs.pop(job_id, None)
                self._subscribers.pop(job_id, None)
        for job_id in expired_ids:
            self._remove_job_dir(job_id)
            removed += 1
        return removed

    async def _cleanup_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.cleanup_interval_seconds)
            removed = self.cleanup_expired_jobs()
            if removed:
                logger.info("Cleaned up %d expired conversion job(s).", removed)

    def _remove_job_dir(self, job_id: str) -> None:
        if not is_valid_job_id(job_id):
            return
        job_dir = (self.settings.download_dir / job_id).resolve()
        if job_dir.is_relative_to(self.settings.download_dir) and job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)

    def _publish(self, job_id: str, snapshot: JobResponse) -> None:
        with self._lock:
            subscribers = list(self._subscribers.get(job_id, []))
        for loop, queue in subscribers:
            def _push(q: asyncio.Queue[JobResponse] = queue, item: JobResponse = snapshot) -> None:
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

    def _execute_job(self, job_id: str, spec: ConversionSpec, cancel_event: threading.Event) -> None:
        def _on_progress(update: ProgressUpdate) -> None:
            with self._lock:
                record = self._jobs.get(job_id)
                if not record or record.status == "cancelled":
                    return
                if update.title:
                    record.title = update.title
                if update.channel:
                    record.channel = update.channel
                if update.thumbnail_url:
                    record.thumbnail_url = update.thumbnail_url
                if update.duration_seconds is not None:
                    record.duration_seconds = update.duration_seconds
                record.status = update.status  # type: ignore[assignment]
                record.stage_label = update.stage_label
                record.progress = update.progress
                record.speed_bps = update.speed_bps
                record.eta_seconds = update.eta_seconds
                record.downloaded_bytes = update.downloaded_bytes
                record.total_bytes = update.total_bytes
                record.updated_at = _utcnow()
                snapshot = record.to_response()
            self._publish(job_id, snapshot)

        if cancel_event.is_set():
            self._remove_job_dir(job_id)
            return

        try:
            result = self._runner(spec, self.settings, cancel_event, _on_progress)
        except JobCancelledError:
            self._remove_job_dir(job_id)
            with self._lock:
                record = self._jobs.get(job_id)
                if not record:
                    return
                record.status = "cancelled"
                record.stage_label = "Cancelled"
                record.speed_bps = None
                record.eta_seconds = None
                record.updated_at = _utcnow()
                snapshot = record.to_response()
            self._publish(job_id, snapshot)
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
                record.speed_bps = None
                record.eta_seconds = None
                record.updated_at = _utcnow()
                snapshot = record.to_response()
            self._publish(job_id, snapshot)
            return
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.exception("Unhandled error executing conversion job %s", job_id)
            self._remove_job_dir(job_id)
            with self._lock:
                record = self._jobs.get(job_id)
                if not record or record.status == "cancelled":
                    return
                record.status = "failed"
                record.stage_label = "Failed"
                record.error = "Unexpected server error during conversion."
                record.speed_bps = None
                record.eta_seconds = None
                record.updated_at = _utcnow()
                snapshot = record.to_response()
            self._publish(job_id, snapshot)
            return

        if cancel_event.is_set():
            self._remove_job_dir(job_id)
            return

        with self._lock:
            record = self._jobs.get(job_id)
            if not record or record.status == "cancelled":
                self._remove_job_dir(job_id)
                return
            record.title = result.title
            record.channel = result.channel
            record.thumbnail_url = result.thumbnail_url
            record.duration_seconds = result.duration_seconds
            record.file_path = result.file_path
            record.filename = result.filename
            record.file_size_bytes = result.file_size_bytes
            record.mime_type = result.mime_type
            record.status = "completed"
            record.stage_label = "Ready to download"
            record.progress = 100.0
            record.speed_bps = None
            record.eta_seconds = None
            record.error = None
            record.updated_at = _utcnow()
            snapshot = record.to_response()
        self._publish(job_id, snapshot)
