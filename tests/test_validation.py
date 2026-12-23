from __future__ import annotations

import pytest

from app.validation import (
    InvalidYouTubeURLError,
    ascii_fallback_filename,
    canonicalize_youtube_url,
    format_duration,
    is_valid_job_id,
    parse_timestamp,
    sanitize_filename,
    sanitize_thumbnail_url,
)


@pytest.mark.parametrize(
    "raw_url, expected_id",
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("http://youtube.com/watch?v=dQw4w9WgXcQ&list=PL12345&t=42s", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?si=abc", "dQw4w9WgXcQ"),
        ("https://m.youtube.com/watch?v=jNQXAC9IVRw", "jNQXAC9IVRw"),
        ("https://music.youtube.com/watch?v=jNQXAC9IVRw", "jNQXAC9IVRw"),
        ("https://www.youtube.com/shorts/aqz-KE-bpKQ", "aqz-KE-bpKQ"),
        ("https://www.youtube.com/embed/aqz-KE-bpKQ", "aqz-KE-bpKQ"),
        ("https://www.youtube.com/live/aqz-KE-bpKQ", "aqz-KE-bpKQ"),
        ("youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_canonicalize_valid_youtube_urls(raw_url: str, expected_id: str) -> None:
    video_id, canonical = canonicalize_youtube_url(raw_url)
    assert video_id == expected_id
    assert canonical == f"https://www.youtube.com/watch?v={expected_id}"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "not a url",
        "https://evil.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com.evil.com/watch?v=dQw4w9WgXcQ",
        "https://127.0.0.1:8000/watch?v=dQw4w9WgXcQ",
        "file:///etc/passwd",
        "ftp://youtube.com/watch?v=dQw4w9WgXcQ",
        "https://user:pass@youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/playlist?list=PL1234567890",
        "https://www.youtube.com/@SomeChannel",
    ],
)
def test_canonicalize_rejects_invalid_and_ssrf_urls(bad_url: str) -> None:
    with pytest.raises(InvalidYouTubeURLError):
        canonicalize_youtube_url(bad_url)


def test_sanitize_thumbnail_url() -> None:
    assert sanitize_thumbnail_url("https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg") is not None
    assert sanitize_thumbnail_url("http://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg") is None
    assert sanitize_thumbnail_url("https://evil.example/image.jpg") is None
    assert sanitize_thumbnail_url(None) is None


def test_sanitize_filename_and_ascii_fallback() -> None:
    assert sanitize_filename('My Video: "Test" / Part * 1?', "mp3") == "My Video Test Part 1.mp3"
    assert sanitize_filename("../../etc/passwd", "mp4") == "etc passwd.mp4"
    assert sanitize_filename("   ...  ", "mp3", fallback="fallback") == "fallback.mp3"
    assert sanitize_filename("a" * 200, "mp3").endswith(".mp3")
    assert len(sanitize_filename("a" * 200, "mp3")) <= 124

    ascii_name = ascii_fallback_filename("Café — Música 🎵.mp3")
    assert ascii_name.isascii()
    assert ascii_name.endswith(".mp3")


def test_parse_timestamp_and_format_duration() -> None:
    assert parse_timestamp(None) is None
    assert parse_timestamp("") is None
    assert parse_timestamp("45") == 45
    assert parse_timestamp("1:30") == 90
    assert parse_timestamp("01:02:03") == 3723
    assert parse_timestamp(12) == 12
    with pytest.raises(ValueError):
        parse_timestamp("1:75")
    with pytest.raises(ValueError):
        parse_timestamp("bad")
    with pytest.raises(ValueError):
        parse_timestamp(-5)

    assert format_duration(None) == "Live"
    assert format_duration(65) == "1:05"
    assert format_duration(3723) == "1:02:03"


def test_is_valid_job_id() -> None:
    assert is_valid_job_id("123e4567-e89b-42d3-a456-426614174000") is True
    assert is_valid_job_id("../etc/passwd") is False
    assert is_valid_job_id("not-a-uuid") is False
