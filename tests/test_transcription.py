from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.converter import JobCancelledError
from app.main import create_app
from app.schemas import GpuStatusResponse, TranscriptSegment, TranscriptWord
from app.transcriber import (
    TranscriptionManager,
    format_transcript_srt,
    format_transcript_txt,
    format_transcript_vtt,
)


class FakeWhisperRuntime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.loaded = False
        self.compute = None

    def status(self) -> GpuStatusResponse:
        return GpuStatusResponse(
            cuda_available=True,
            device_name="Mock RTX 4050",
            vram_total_mb=5821,
            vram_free_mb=5700 if not self.loaded else 3800,
            model_name=self.settings.whisper_model,
            model_cached=True,
            model_loaded=self.loaded,
            loaded_compute_type=self.compute,
            idle_unload_seconds=self.settings.whisper_idle_unload_seconds,
        )

    def acquire_and_transcribe(
        self,
        *,
        audio_path: Path,
        language: str,
        compute_type: str,
        beam_size: int,
        vad_filter: bool,
        word_timestamps: bool,
        initial_prompt: str | None,
        cancel_event: threading.Event,
        on_stage,
    ):
        del audio_path, beam_size, vad_filter, initial_prompt
        self.loaded = True
        self.compute = compute_type
        on_stage("loading_model", "Loading large-v3...", 30.0)
        if cancel_event.is_set():
            raise JobCancelledError("Cancelled")
        on_stage("transcribing", "Transcribing...", 70.0)
        segs = [
            TranscriptSegment(
                id=1,
                start=0.0,
                end=2.5,
                text="Hello and welcome to WaveCut.",
                words=[TranscriptWord(start=0.0, end=0.5, word="Hello")] if word_timestamps else [],
            ),
            TranscriptSegment(id=2, start=2.5, end=5.125, text="This transcript runs locally on GPU."),
        ]
        return (language if language != "auto" else "en"), 0.992, segs, "cuda", 0.42

    def unload_now(self) -> bool:
        was = self.loaded
        self.loaded = False
        self.compute = None
        return was

    def maybe_unload_idle(self) -> bool:
        return False


def _fake_audio_downloader(*, url, output_dir: Path, settings, start_seconds, end_seconds, cancel_event, on_progress):
    del settings, start_seconds, end_seconds
    if cancel_event.is_set():
        raise JobCancelledError("Cancelled")
    output_dir.mkdir(parents=True, exist_ok=True)
    audio = output_dir / "audio.m4a"
    audio.write_bytes(b"fake-m4a-audio-bytes")
    on_progress(
        {
            "status": "downloading",
            "stage_label": "Downloading audio track...",
            "progress": 20.0,
            "title": "Demo English Talk",
            "channel": "Tech Channel",
            "duration_seconds": 120,
        }
    )
    return (
        "dQw4w9WgXcQ",
        url,
        "Demo English Talk",
        "Tech Channel",
        120,
        "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
        audio,
        "audio/mp4",
    )


def _wait_terminal(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = client.get(f"/api/transcriptions/{job_id}")
        assert r.status_code == 200
        body = r.json()
        if body["status"] in {"completed", "failed", "cancelled"}:
            return body
        time.sleep(0.05)
    raise AssertionError("Transcription job did not finish in time.")


def test_formatters_txt_srt_vtt() -> None:
    segs = [
        TranscriptSegment(id=1, start=1.2, end=3.45, text="First line."),
        TranscriptSegment(id=2, start=65.0, end=68.005, text="Second line."),
    ]
    assert format_transcript_txt(segs, include_timestamps=False) == "First line. Second line."
    assert format_transcript_txt(segs, include_timestamps=True) == "[00:01] First line.\n[01:05] Second line."

    srt = format_transcript_srt(segs)
    assert "1\n00:00:01,200 --> 00:00:03,450\nFirst line." in srt
    assert "2\n00:01:05,000 --> 00:01:08,005\nSecond line." in srt

    vtt = format_transcript_vtt(segs)
    assert vtt.startswith("WEBVTT\n\n")
    assert "00:00:01.200 --> 00:00:03.450" in vtt


def test_transcription_api_lifecycle_exports_and_unload(tmp_path: Path) -> None:
    settings = Settings(
        download_dir=tmp_path / "downloads",
        static_dir=Path(__file__).resolve().parent.parent / "static",
    )
    runtime = FakeWhisperRuntime(settings)
    manager = TranscriptionManager(settings, runtime=runtime, downloader=_fake_audio_downloader)
    app = create_app(settings=settings, transcription_manager=manager)

    with TestClient(app) as client:
        st = client.get("/api/transcriptions/status")
        assert st.status_code == 200
        assert st.json()["model_loaded"] is False
        assert st.json()["model_name"] == "large-v3"

        bad = client.post("/api/transcriptions", json={"url": "https://evil.example/v"})
        assert bad.status_code == 422

        created = client.post(
            "/api/transcriptions",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "language": "en",
                "compute_type": "int8_float16",
                "vad_filter": True,
                "word_timestamps": True,
            },
        )
        assert created.status_code == 201
        job_id = created.json()["id"]

        done = _wait_terminal(client, job_id)
        assert done["status"] == "completed"
        assert done["language_detected"] == "en"
        assert done["word_count"] == 11
        assert len(done["segments"]) == 2
        assert done["segments"][0]["words"][0]["word"] == "Hello"
        assert done["audio_url"] == f"/api/transcriptions/{job_id}/audio"

        # Verify audio streaming endpoint
        audio = client.get(done["audio_url"])
        assert audio.status_code == 200
        assert audio.content == b"fake-m4a-audio-bytes"

        # Verify all exports
        txt = client.get(f"/api/transcriptions/{job_id}/export?format=txt")
        assert txt.status_code == 200
        assert "[00:00] Hello and welcome to WaveCut." in txt.text

        srt = client.get(f"/api/transcriptions/{job_id}/export?format=srt")
        assert srt.status_code == 200
        assert "00:00:00,000 --> 00:00:02,500" in srt.text

        vtt = client.get(f"/api/transcriptions/{job_id}/export?format=vtt")
        assert vtt.status_code == 200
        assert vtt.text.startswith("WEBVTT")

        js = client.get(f"/api/transcriptions/{job_id}/export?format=json")
        assert js.status_code == 200
        assert json.loads(js.text)["title"] == "Demo English Talk"

        # Verify manual GPU unload frees model state
        assert client.get("/api/transcriptions/status").json()["model_loaded"] is True
        unloaded = client.post("/api/transcriptions/unload")
        assert unloaded.status_code == 200
        assert unloaded.json()["unloaded"] is True
        assert unloaded.json()["gpu"]["model_loaded"] is False

        # Delete removes job and audio
        assert client.delete(f"/api/transcriptions/{job_id}").status_code == 204
        assert client.get(f"/api/transcriptions/{job_id}").status_code == 404
        assert client.get(f"/api/transcriptions/{job_id}/audio").status_code == 404
