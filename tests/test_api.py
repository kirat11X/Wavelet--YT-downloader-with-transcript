from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.converter import ConversionError, ConversionResult, ConversionSpec, JobCancelledError, ProgressUpdate
from app.main import create_app
from app.schemas import VideoInfoResponse


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        download_dir=tmp_path / "downloads",
        static_dir=Path(__file__).resolve().parent.parent / "static",
        max_workers=2,
        **overrides,
    )


def _fake_success_runner(spec: ConversionSpec, _settings: Settings, cancel_event: threading.Event, on_progress) -> ConversionResult:
    on_progress(
        ProgressUpdate(
            status="downloading",
            stage_label="Downloading...",
            progress=40.0,
            speed_bps=2_000_000.0,
            eta_seconds=2,
            title="Test Track — Café",
            channel="Demo Channel",
            thumbnail_url="https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
            duration_seconds=120,
        )
    )
    if cancel_event.is_set():
        raise JobCancelledError("Cancelled")
    spec.output_dir.mkdir(parents=True, exist_ok=True)
    out = spec.output_dir / f"output.{spec.output_format}"
    payload = b"ID3fake-mp3-bytes" if spec.output_format == "mp3" else b"\x00\x00\x00\x18ftypmp42"
    out.write_bytes(payload)
    return ConversionResult(
        video_id="dQw4w9WgXcQ",
        canonical_url=spec.url,
        title="Test Track — Café",
        channel="Demo Channel",
        duration_seconds=120,
        thumbnail_url="https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
        file_path=out,
        filename=f"Test Track — Café.{spec.output_format}",
        file_size_bytes=len(payload),
        mime_type="audio/mpeg" if spec.output_format == "mp3" else "video/mp4",
    )


def _wait_for_terminal(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in {"completed", "failed", "cancelled"}:
            return body
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_health_and_static_index(tmp_path: Path) -> None:
    app = create_app(settings=_make_settings(tmp_path), runner=_fake_success_runner)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.headers["x-content-type-options"] == "nosniff"
        body = health.json()
        assert body["status"] in {"ok", "degraded"}
        assert "yt_dlp_version" in body

        index = client.get("/")
        assert index.status_code == 200
        assert "WaveCut" in index.text


def test_info_endpoint_validation_and_mocked_metadata(tmp_path: Path) -> None:
    app = create_app(settings=_make_settings(tmp_path), runner=_fake_success_runner)
    mocked = VideoInfoResponse(
        video_id="dQw4w9WgXcQ",
        canonical_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        title="Mock Video",
        channel="Mock Channel",
        duration_seconds=213,
        duration_label="3:33",
        thumbnail_url="https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
        view_count=1000,
        upload_date="2024-01-01",
        available_heights=[1080, 720, 480],
    )
    with TestClient(app) as client:
        bad = client.post("/api/info", json={"url": "https://evil.example/video"})
        assert bad.status_code == 422

        with patch("app.main.fetch_video_info", return_value=mocked):
            ok = client.post("/api/info", json={"url": "https://youtu.be/dQw4w9WgXcQ"})
            assert ok.status_code == 200
            assert ok.json()["video_id"] == "dQw4w9WgXcQ"
            assert ok.json()["available_heights"] == [1080, 720, 480]


def test_job_lifecycle_mp3_download_and_inline_preview(tmp_path: Path) -> None:
    app = create_app(settings=_make_settings(tmp_path), runner=_fake_success_runner)
    with TestClient(app) as client:
        created = client.post(
            "/api/jobs",
            json={
                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "format": "mp3",
                "audio_quality": "320",
                "embed_metadata": True,
            },
        )
        assert created.status_code == 201
        job_id = created.json()["id"]

        done = _wait_for_terminal(client, job_id)
        assert done["status"] == "completed"
        assert done["progress"] == 100.0
        assert done["mime_type"] == "audio/mpeg"
        assert done["download_url"] == f"/api/jobs/{job_id}/file"

        # Attachment download
        dl = client.get(done["download_url"])
        assert dl.status_code == 200
        assert dl.content == b"ID3fake-mp3-bytes"
        assert dl.headers["content-type"].startswith("audio/mpeg")
        assert "attachment;" in dl.headers["content-disposition"]
        assert "filename*=UTF-8''" in dl.headers["content-disposition"]

        # Inline preview
        inline = client.get(done["preview_url"])
        assert inline.status_code == 200
        assert "inline;" in inline.headers["content-disposition"]

        # SSE emits terminal snapshot cleanly
        with client.stream("GET", f"/api/jobs/{job_id}/events") as stream:
            assert stream.status_code == 200
            lines = [line for line in stream.iter_lines() if line.startswith("data: ")]
            assert len(lines) >= 1
            payload = json.loads(lines[-1].removeprefix("data: "))
            assert payload["status"] == "completed"

        # Delete removes job & file
        deleted = client.delete(f"/api/jobs/{job_id}")
        assert deleted.status_code == 204
        assert client.get(f"/api/jobs/{job_id}").status_code == 404
        assert client.get(f"/api/jobs/{job_id}/file").status_code == 404


def test_job_lifecycle_mp4_and_invalid_trim(tmp_path: Path) -> None:
    app = create_app(settings=_make_settings(tmp_path), runner=_fake_success_runner)
    with TestClient(app) as client:
        bad_trim = client.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "format": "mp4",
                "start_time": "2:00",
                "end_time": "1:00",
            },
        )
        assert bad_trim.status_code == 422

        created = client.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "format": "mp4",
                "video_quality": "720",
                "video_codec": "compatible",
                "start_time": "0:05",
                "end_time": "0:25",
            },
        )
        assert created.status_code == 201
        done = _wait_for_terminal(client, created.json()["id"])
        assert done["status"] == "completed"
        assert done["start_seconds"] == 5
        assert done["end_seconds"] == 25
        assert done["mime_type"] == "video/mp4"


def test_job_failure_and_cancellation_and_path_traversal(tmp_path: Path) -> None:
    def failing_runner(_spec, _settings, _cancel, _progress):
        raise ConversionError("This video is private and cannot be downloaded.")

    app_fail = create_app(settings=_make_settings(tmp_path), runner=failing_runner)
    with TestClient(app_fail) as client:
        r = client.post("/api/jobs", json={"url": "https://youtu.be/dQw4w9WgXcQ", "format": "mp3"})
        done = _wait_for_terminal(client, r.json()["id"])
        assert done["status"] == "failed"
        assert "private" in done["error"].lower()

        assert client.get("/api/jobs/../../etc/passwd").status_code == 404
        assert client.get("/api/jobs/not-a-uuid/file").status_code == 404

    started = threading.Event()

    def slow_runner(_spec, _settings, cancel_event: threading.Event, on_progress):
        started.set()
        on_progress(ProgressUpdate(status="downloading", stage_label="Downloading...", progress=15.0))
        cancel_event.wait(timeout=5.0)
        raise JobCancelledError("Cancelled by user.")

    app_cancel = create_app(settings=_make_settings(tmp_path), runner=slow_runner)
    with TestClient(app_cancel) as client:
        r = client.post("/api/jobs", json={"url": "https://youtu.be/dQw4w9WgXcQ", "format": "mp4"})
        job_id = r.json()["id"]
        assert started.wait(timeout=2.0)
        cancelled = client.post(f"/api/jobs/{job_id}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"
        assert client.get(f"/api/jobs/{job_id}/file").status_code == 404
