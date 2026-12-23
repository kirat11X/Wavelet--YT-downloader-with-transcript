from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .validation import canonicalize_youtube_url, parse_timestamp

OutputFormat = Literal["mp3", "mp4"]
AudioQuality = Literal["320", "192", "128", "vbr0"]
VideoQuality = Literal["best", "1080", "720", "480", "360"]
VideoCodecPreference = Literal["compatible", "best"]
JobStatus = Literal["queued", "downloading", "converting", "completed", "failed", "cancelled"]
ComputeType = Literal["int8_float16", "float16", "int8"]
TranscriptionStatus = Literal["queued", "downloading", "loading_model", "transcribing", "completed", "failed", "cancelled"]
TranscriptExportFormat = Literal["txt", "srt", "vtt", "json"]


class VideoInfoRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    url: str = Field(min_length=1, max_length=2048)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        canonicalize_youtube_url(value)
        return value


class VideoInfoResponse(BaseModel):
    video_id: str
    canonical_url: str
    title: str
    channel: str
    duration_seconds: int | None
    duration_label: str
    thumbnail_url: str | None
    view_count: int | None
    upload_date: str | None
    is_live: bool = False
    available_heights: list[int] = Field(default_factory=list)
    recommended_mp3_qualities: list[AudioQuality] = Field(default_factory=lambda: ["320", "192", "128", "vbr0"])
    recommended_mp4_qualities: list[VideoQuality] = Field(default_factory=lambda: ["best", "1080", "720", "480", "360"])


class CreateJobRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    url: str = Field(min_length=1, max_length=2048)
    format: OutputFormat = "mp3"
    audio_quality: AudioQuality = "192"
    video_quality: VideoQuality = "1080"
    video_codec: VideoCodecPreference = "compatible"
    embed_metadata: bool = True
    start_time: str | int | None = None
    end_time: str | int | None = None

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        canonicalize_youtube_url(value)
        return value

    @model_validator(mode="after")
    def validate_trim_range(self) -> CreateJobRequest:
        start = parse_timestamp(self.start_time)
        end = parse_timestamp(self.end_time)
        if start is not None and end is not None and end <= start:
            raise ValueError("End time must be greater than start time.")
        return self


class JobResponse(BaseModel):
    id: str
    video_id: str
    canonical_url: str
    title: str
    channel: str | None = None
    thumbnail_url: str | None = None
    duration_seconds: int | None = None
    format: OutputFormat
    quality_label: str
    embed_metadata: bool = True
    start_seconds: int | None = None
    end_seconds: int | None = None
    status: JobStatus
    stage_label: str
    progress: float = 0.0
    speed_bps: float | None = None
    eta_seconds: int | None = None
    downloaded_bytes: int | None = None
    total_bytes: int | None = None
    filename: str | None = None
    file_size_bytes: int | None = None
    mime_type: str | None = None
    error: str | None = None
    download_url: str | None = None
    preview_url: str | None = None
    created_at: datetime
    updated_at: datetime


class GpuStatusResponse(BaseModel):
    cuda_available: bool
    device_name: str
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    model_name: str
    model_cached: bool
    model_loaded: bool
    loaded_compute_type: str | None = None
    idle_unload_seconds: int


class TranscriptWord(BaseModel):
    start: float
    end: float
    word: str


class TranscriptSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: list[TranscriptWord] = Field(default_factory=list)


class CreateTranscriptionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    url: str = Field(min_length=1, max_length=2048)
    language: str = Field(default="en", min_length=2, max_length=12)
    compute_type: ComputeType = "int8_float16"
    beam_size: int = Field(default=5, ge=1, le=10)
    vad_filter: bool = True
    word_timestamps: bool = False
    initial_prompt: str | None = Field(default=None, max_length=400)
    start_time: str | int | None = None
    end_time: str | int | None = None

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        canonicalize_youtube_url(value)
        return value

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned == "auto":
            return "auto"
        if not cleaned.isalpha() or len(cleaned) not in {2, 3}:
            raise ValueError("Use 'auto' or a 2-3 letter language code such as 'en'.")
        return cleaned

    @model_validator(mode="after")
    def validate_trim_range(self) -> CreateTranscriptionRequest:
        start = parse_timestamp(self.start_time)
        end = parse_timestamp(self.end_time)
        if start is not None and end is not None and end <= start:
            raise ValueError("End time must be greater than start time.")
        return self


class TranscriptionJobResponse(BaseModel):
    id: str
    video_id: str
    canonical_url: str
    title: str
    channel: str | None = None
    thumbnail_url: str | None = None
    duration_seconds: int | None = None
    model_name: str
    compute_type: ComputeType
    device: str = "cuda"
    language_requested: str
    language_detected: str | None = None
    language_probability: float | None = None
    vad_filter: bool = True
    word_timestamps: bool = False
    start_seconds: int | None = None
    end_seconds: int | None = None
    status: TranscriptionStatus
    stage_label: str
    progress: float = 0.0
    processing_seconds: float | None = None
    word_count: int = 0
    segment_count: int = 0
    full_text: str = ""
    segments: list[TranscriptSegment] = Field(default_factory=list)
    audio_url: str | None = None
    export_urls: dict[str, str] = Field(default_factory=dict)
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    yt_dlp_version: str
    ffmpeg_available: bool
    ffprobe_available: bool
    active_jobs: int
    total_jobs: int
    max_duration_seconds: int
    gpu: GpuStatusResponse | None = None
