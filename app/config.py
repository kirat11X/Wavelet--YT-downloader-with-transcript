from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    download_dir: Path = field(
        default_factory=lambda: Path(os.getenv("YT_CONVERTER_DOWNLOAD_DIR", str(BASE_DIR / "downloads"))).resolve()
    )
    static_dir: Path = field(default_factory=lambda: (BASE_DIR / "static").resolve())
    max_workers: int = field(default_factory=lambda: max(1, int(os.getenv("YT_CONVERTER_MAX_WORKERS", "3"))))
    max_active_jobs: int = field(default_factory=lambda: max(1, int(os.getenv("YT_CONVERTER_MAX_ACTIVE_JOBS", "20"))))
    max_duration_seconds: int = field(
        default_factory=lambda: max(60, int(os.getenv("YT_CONVERTER_MAX_DURATION_SECONDS", "7200")))
    )
    job_ttl_seconds: int = field(default_factory=lambda: max(60, int(os.getenv("YT_CONVERTER_JOB_TTL_SECONDS", "3600"))))
    cleanup_interval_seconds: int = field(
        default_factory=lambda: max(30, int(os.getenv("YT_CONVERTER_CLEANUP_INTERVAL_SECONDS", "300")))
    )
    socket_timeout_seconds: int = field(
        default_factory=lambda: max(5, int(os.getenv("YT_CONVERTER_SOCKET_TIMEOUT", "30")))
    )
    whisper_model: str = field(default_factory=lambda: os.getenv("YT_CONVERTER_WHISPER_MODEL", "large-v3"))
    whisper_compute_type: str = field(
        default_factory=lambda: os.getenv("YT_CONVERTER_WHISPER_COMPUTE_TYPE", "int8_float16")
    )
    whisper_idle_unload_seconds: int = field(
        default_factory=lambda: max(30, int(os.getenv("YT_CONVERTER_WHISPER_IDLE_UNLOAD", "180")))
    )
    transcription_max_active: int = field(
        default_factory=lambda: max(1, int(os.getenv("YT_CONVERTER_MAX_TRANSCRIPTIONS", "10")))
    )


def get_settings() -> Settings:
    settings = Settings()
    settings.download_dir.mkdir(parents=True, exist_ok=True)
    return settings
