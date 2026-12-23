from __future__ import annotations

import asyncio
import json
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated
from urllib.parse import quote

import yt_dlp
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .converter import ConversionError, fetch_video_info
from .jobs import TERMINAL_STATUSES, JobCapacityError, JobManager
from .schemas import (
    CreateJobRequest,
    CreateTranscriptionRequest,
    GpuStatusResponse,
    HealthResponse,
    JobResponse,
    TranscriptExportFormat,
    TranscriptionJobResponse,
    VideoInfoRequest,
    VideoInfoResponse,
)
from .transcriber import (
    TRANSCRIPTION_TERMINAL_STATUSES,
    TranscriptionCapacityError,
    TranscriptionManager,
    format_transcript_srt,
    format_transcript_txt,
    format_transcript_vtt,
)
from .validation import ascii_fallback_filename, sanitize_filename


def get_cfg(request: Request) -> Settings:
    return request.app.state.settings


def get_manager(request: Request) -> JobManager:
    return request.app.state.job_manager


def get_transcriber(request: Request) -> TranscriptionManager:
    return request.app.state.transcription_manager


ConfigDep = Annotated[Settings, Depends(get_cfg)]
ManagerDep = Annotated[JobManager, Depends(get_manager)]
TranscriberDep = Annotated[TranscriptionManager, Depends(get_transcriber)]


def create_app(
    settings: Settings | None = None,
    runner=None,
    transcription_manager: TranscriptionManager | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    app_settings.download_dir.mkdir(parents=True, exist_ok=True)
    manager = JobManager(app_settings, runner=runner) if runner is not None else JobManager(app_settings)
    transcriber = transcription_manager if transcription_manager is not None else TranscriptionManager(app_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        manager.start_background_tasks()
        transcriber.start_background_tasks()
        yield
        await transcriber.shutdown()
        await manager.shutdown()

    app = FastAPI(
        title="WaveCut — YouTube to MP3, MP4 & Transcripts",
        version="1.1.0",
        description="Local YouTube to MP3, MP4, and Whisper large-v3 transcription web app.",
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.state.job_manager = manager
    app.state.transcription_manager = transcriber

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    async def health(cfg: ConfigDep, jobs: ManagerDep, asr: TranscriberDep) -> HealthResponse:
        ffmpeg_ok = shutil.which("ffmpeg") is not None
        ffprobe_ok = shutil.which("ffprobe") is not None
        return HealthResponse(
            status="ok" if ffmpeg_ok else "degraded",
            yt_dlp_version=yt_dlp.version.__version__,
            ffmpeg_available=ffmpeg_ok,
            ffprobe_available=ffprobe_ok,
            active_jobs=jobs.count_active() + asr.count_active(),
            total_jobs=jobs.count_total(),
            max_duration_seconds=cfg.max_duration_seconds,
            gpu=asr.gpu_status(),
        )

    @app.post("/api/info", response_model=VideoInfoResponse, tags=["converter"])
    async def video_info(payload: VideoInfoRequest, cfg: ConfigDep) -> VideoInfoResponse:
        try:
            return await asyncio.to_thread(fetch_video_info, payload.url, cfg)
        except ConversionError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    @app.post("/api/jobs", response_model=JobResponse, status_code=status.HTTP_201_CREATED, tags=["jobs"])
    async def create_job(payload: CreateJobRequest, jobs: ManagerDep) -> JobResponse:
        try:
            return jobs.create_job(payload)
        except JobCapacityError as exc:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    @app.get("/api/jobs", response_model=list[JobResponse], tags=["jobs"])
    async def list_jobs(jobs: ManagerDep) -> list[JobResponse]:
        return jobs.list_jobs()

    @app.get("/api/jobs/{job_id}", response_model=JobResponse, tags=["jobs"])
    async def get_job(job_id: str, jobs: ManagerDep) -> JobResponse:
        record = jobs.get_job(job_id)
        if not record:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        return record

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobResponse, tags=["jobs"])
    async def cancel_job(job_id: str, jobs: ManagerDep) -> JobResponse:
        record = jobs.cancel_job(job_id)
        if not record:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        return record

    @app.delete("/api/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["jobs"])
    async def delete_job(job_id: str, jobs: ManagerDep) -> Response:
        deleted = jobs.delete_job(job_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.get("/api/jobs/{job_id}/events", tags=["jobs"])
    async def stream_job_events(job_id: str, request: Request, jobs: ManagerDep) -> StreamingResponse:
        loop = asyncio.get_running_loop()
        subscribed = jobs.subscribe_with_snapshot(job_id, loop)
        if subscribed is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        current, queue = subscribed

        async def event_generator() -> AsyncIterator[str]:
            try:
                yield f"data: {json.dumps(current.model_dump(mode='json'))}\n\n"
                if current.status in TERMINAL_STATUSES:
                    return
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        update = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    yield f"data: {json.dumps(update.model_dump(mode='json'))}\n\n"
                    if update.status in TERMINAL_STATUSES:
                        break
            finally:
                jobs.unsubscribe(job_id, queue)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/jobs/{job_id}/file", tags=["jobs"])
    async def download_job_file(
        job_id: str,
        jobs: ManagerDep,
        inline: bool = Query(default=False),
    ) -> FileResponse:
        entry = jobs.get_completed_file(job_id)
        if not entry:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not ready or expired.")
        file_path, filename, mime_type = entry
        ascii_name = ascii_fallback_filename(filename)
        encoded_name = quote(filename, safe="")
        disposition = "inline" if inline else "attachment"
        return FileResponse(
            path=file_path,
            media_type=mime_type,
            headers={
                "Content-Disposition": f'{disposition}; filename="{ascii_name}"; filename*=UTF-8\'\'{encoded_name}',
                "Cache-Control": "private, max-age=300",
            },
        )

    @app.get("/api/transcriptions/status", response_model=GpuStatusResponse, tags=["transcription"])
    async def transcription_status(asr: TranscriberDep) -> GpuStatusResponse:
        return asr.gpu_status()

    @app.post("/api/transcriptions/unload", tags=["transcription"])
    async def unload_transcription_model(asr: TranscriberDep) -> dict[str, object]:
        unloaded, gpu = asr.unload_model()
        return {"unloaded": unloaded, "gpu": gpu.model_dump(mode="json")}

    @app.post(
        "/api/transcriptions",
        response_model=TranscriptionJobResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["transcription"],
    )
    async def create_transcription(
        payload: CreateTranscriptionRequest, asr: TranscriberDep
    ) -> TranscriptionJobResponse:
        try:
            return asr.create_job(payload)
        except TranscriptionCapacityError as exc:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    @app.get("/api/transcriptions", response_model=list[TranscriptionJobResponse], tags=["transcription"])
    async def list_transcriptions(asr: TranscriberDep) -> list[TranscriptionJobResponse]:
        return asr.list_jobs(include_segments=False)

    @app.get("/api/transcriptions/{job_id}", response_model=TranscriptionJobResponse, tags=["transcription"])
    async def get_transcription(job_id: str, asr: TranscriberDep) -> TranscriptionJobResponse:
        record = asr.get_job(job_id)
        if not record:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transcription job not found.")
        return record

    @app.post("/api/transcriptions/{job_id}/cancel", response_model=TranscriptionJobResponse, tags=["transcription"])
    async def cancel_transcription(job_id: str, asr: TranscriberDep) -> TranscriptionJobResponse:
        record = asr.cancel_job(job_id)
        if not record:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transcription job not found.")
        return record

    @app.delete("/api/transcriptions/{job_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["transcription"])
    async def delete_transcription(job_id: str, asr: TranscriberDep) -> Response:
        if not asr.delete_job(job_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transcription job not found.")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.get("/api/transcriptions/{job_id}/events", tags=["transcription"])
    async def stream_transcription_events(
        job_id: str, request: Request, asr: TranscriberDep
    ) -> StreamingResponse:
        loop = asyncio.get_running_loop()
        subscribed = asr.subscribe_with_snapshot(job_id, loop)
        if subscribed is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transcription job not found.")
        current, queue = subscribed

        async def event_generator() -> AsyncIterator[str]:
            try:
                yield f"data: {json.dumps(current.model_dump(mode='json'))}\n\n"
                if current.status in TRANSCRIPTION_TERMINAL_STATUSES:
                    return
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        update = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    yield f"data: {json.dumps(update.model_dump(mode='json'))}\n\n"
                    if update.status in TRANSCRIPTION_TERMINAL_STATUSES:
                        break
            finally:
                asr.unsubscribe(job_id, queue)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/transcriptions/{job_id}/audio", tags=["transcription"])
    async def stream_transcription_audio(job_id: str, asr: TranscriberDep) -> FileResponse:
        entry = asr.get_audio_file(job_id)
        if not entry:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio not ready or expired.")
        audio_path, mime_type = entry
        return FileResponse(path=audio_path, media_type=mime_type, headers={"Cache-Control": "private, max-age=300"})

    @app.get("/api/transcriptions/{job_id}/export", tags=["transcription"])
    async def export_transcription(
        job_id: str,
        asr: TranscriberDep,
        export_format: TranscriptExportFormat = Query(default="txt", alias="format"),
        timestamps: bool = Query(default=True),
    ) -> Response:
        record = asr.get_job(job_id)
        if not record or record.status != "completed":
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transcript not ready or expired.")

        if export_format == "txt":
            content = format_transcript_txt(record.segments, include_timestamps=timestamps) + "\n"
            media_type = "text/plain; charset=utf-8"
        elif export_format == "srt":
            content = format_transcript_srt(record.segments)
            media_type = "application/x-subrip; charset=utf-8"
        elif export_format == "vtt":
            content = format_transcript_vtt(record.segments)
            media_type = "text/vtt; charset=utf-8"
        else:
            content = json.dumps(
                {
                    "title": record.title,
                    "channel": record.channel,
                    "video_id": record.video_id,
                    "canonical_url": record.canonical_url,
                    "model_name": record.model_name,
                    "compute_type": record.compute_type,
                    "language_detected": record.language_detected,
                    "language_probability": record.language_probability,
                    "duration_seconds": record.duration_seconds,
                    "word_count": record.word_count,
                    "full_text": record.full_text,
                    "segments": [seg.model_dump(mode="json") for seg in record.segments],
                },
                indent=2,
                ensure_ascii=False,
            )
            media_type = "application/json; charset=utf-8"

        filename = sanitize_filename(record.title, export_format, fallback=record.video_id)
        ascii_name = ascii_fallback_filename(filename)
        encoded_name = quote(filename, safe="")
        return Response(
            content=content.encode("utf-8"),
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{encoded_name}',
                "Cache-Control": "private, max-age=300",
            },
        )

    if app_settings.static_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(app_settings.static_dir), html=True), name="static")

    return app


app = create_app()
