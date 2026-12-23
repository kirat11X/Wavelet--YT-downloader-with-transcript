from __future__ import annotations

import re
import unicodedata
from urllib.parse import parse_qs, urlsplit

ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtube-nocookie.com",
        "www.youtube-nocookie.com",
        "youtu.be",
        "www.youtu.be",
    }
)

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
ALLOWED_THUMBNAIL_HOSTS: frozenset[str] = frozenset(
    {"i.ytimg.com", "i1.ytimg.com", "i2.ytimg.com", "i3.ytimg.com", "i4.ytimg.com", "i9.ytimg.com", "img.youtube.com"}
)
INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]+')
MULTISPACE_RE = re.compile(r"\s+")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


class InvalidYouTubeURLError(ValueError):
    """Raised when a supplied URL is not a valid single YouTube video URL."""


def extract_youtube_video_id(raw_url: str) -> str:
    """Validate and extract the canonical 11-character YouTube video ID.

    Rejects non-http(s) schemes, non-YouTube hosts, credentials in URLs,
    and malformed IDs so the backend never forwards arbitrary URLs to yt-dlp.
    """
    if not raw_url or not isinstance(raw_url, str):
        raise InvalidYouTubeURLError("Please enter a YouTube URL.")

    candidate = raw_url.strip()
    if len(candidate) > 2048:
        raise InvalidYouTubeURLError("URL is too long.")

    # Allow pasting bare youtube.com/... or youtu.be/... without scheme.
    if not candidate.startswith(("http://", "https://")):
        if "://" in candidate:
            raise InvalidYouTubeURLError("Only http and https YouTube URLs are supported.")
        candidate = f"https://{candidate}"

    parsed = urlsplit(candidate)
    if parsed.scheme not in {"http", "https"}:
        raise InvalidYouTubeURLError("Only http and https YouTube URLs are supported.")
    if parsed.username or parsed.password:
        raise InvalidYouTubeURLError("URLs containing credentials are not allowed.")

    host = (parsed.hostname or "").lower().rstrip(".")
    if host not in ALLOWED_HOSTS:
        raise InvalidYouTubeURLError("Please provide a valid YouTube link (youtube.com or youtu.be).")

    segments = [seg for seg in parsed.path.split("/") if seg]
    video_id: str | None = None

    if host in {"youtu.be", "www.youtu.be"}:
        if segments:
            video_id = segments[0]
    else:
        query = parse_qs(parsed.query)
        if segments == ["watch"] or not segments:
            values = query.get("v")
            if values:
                video_id = values[0]
        elif len(segments) >= 2 and segments[0] in {"shorts", "embed", "live", "v"}:
            video_id = segments[1]

    if not video_id or not VIDEO_ID_RE.match(video_id):
        raise InvalidYouTubeURLError(
            "Could not find a valid YouTube video ID. Paste a link to a single video, Short, or live stream."
        )

    return video_id


def canonicalize_youtube_url(raw_url: str) -> tuple[str, str]:
    """Return `(video_id, canonical_url)` for a valid YouTube link."""
    video_id = extract_youtube_video_id(raw_url)
    return video_id, f"https://www.youtube.com/watch?v={video_id}"


def sanitize_thumbnail_url(url: str | None) -> str | None:
    """Return the thumbnail URL only if it points to an HTTPS YouTube image host."""
    if not url:
        return None
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme == "https" and host in ALLOWED_THUMBNAIL_HOSTS:
        return url.strip()
    return None


def sanitize_filename(title: str, extension: str, fallback: str = "youtube-media") -> str:
    """Build a safe, readable download filename with the given extension."""
    ext = extension.lstrip(".").lower()
    cleaned = unicodedata.normalize("NFKC", title or "")
    cleaned = INVALID_FILENAME_CHARS_RE.sub(" ", cleaned)
    cleaned = MULTISPACE_RE.sub(" ", cleaned).strip(" ._")
    if not cleaned:
        cleaned = fallback
    if len(cleaned) > 120:
        cleaned = cleaned[:120].rstrip(" ._")
    return f"{cleaned}.{ext}"


def ascii_fallback_filename(filename: str) -> str:
    """Create an ASCII-only fallback for Content-Disposition headers."""
    stem, dot, ext = filename.rpartition(".")
    if not dot:
        stem, ext = filename, ""
    ascii_stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    ascii_stem = INVALID_FILENAME_CHARS_RE.sub("_", ascii_stem)
    ascii_stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", ascii_stem)
    ascii_stem = MULTISPACE_RE.sub(" ", ascii_stem).strip(" ._") or "download"
    return f"{ascii_stem}.{ext}" if ext else ascii_stem


def is_valid_job_id(job_id: str) -> bool:
    """Return True if job_id is a strict lowercase UUID4 string."""
    return bool(UUID_RE.match(job_id or ""))


def parse_timestamp(value: str | int | float | None) -> int | None:
    """Parse seconds or HH:MM:SS / MM:SS into non-negative integer seconds."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError("Timestamp cannot be negative.")
        return int(value)

    text = value.strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)

    parts = text.split(":")
    if len(parts) not in {2, 3} or not all(p.isdigit() for p in parts):
        raise ValueError("Use seconds or MM:SS / HH:MM:SS format.")

    nums = [int(p) for p in parts]
    if len(nums) == 2:
        minutes, seconds = nums
        if seconds >= 60:
            raise ValueError("Seconds must be less than 60.")
        return minutes * 60 + seconds

    hours, minutes, seconds = nums
    if minutes >= 60 or seconds >= 60:
        raise ValueError("Minutes and seconds must be less than 60.")
    return hours * 3600 + minutes * 60 + seconds


def format_duration(seconds: int | float | None) -> str:
    """Format seconds as M:SS or H:MM:SS."""
    if seconds is None:
        return "Live"
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
