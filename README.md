# Wavelet (WaveCut) — YouTube to MP3, MP4 & Whisper Transcripts

A clean, dark-mode local web application for converting YouTube videos, Shorts, and completed live streams to **MP3 audio**, **MP4 video**, or **accurate local transcripts** powered by `yt-dlp`, `ffmpeg`, and **`faster-whisper large-v3`**.

## Features

- **YouTube to MP3** — `320 kbps` CBR, `192 kbps` Balanced, `128 kbps` Compact, or `VBR 0` archival quality via `libmp3lame`, with optional embedded cover art and ID3 metadata tags.
- **YouTube to MP4** — `Best available`, `1080p`, `720p`, `480p`, or `360p` with choice of **H.264 + AAC (universal compatibility)** or **Best codec (VP9 / AV1)** remuxed with `faststart`.
- **Transcribe Tab (Local Whisper `large-v3`)**:
  - Optimized for **6 GB VRAM GPUs** (tested on RTX 4050 Laptop GPU, 5,821 MB VRAM):
    - `int8_float16` (default): **~1.83 GB VRAM** used (~3.9 GB free).
    - `float16` (max precision): **~3.74 GB VRAM** used (~2.0 GB free).
    - Falls back to CPU (`int8`) automatically if no CUDA GPU is available.
  - **Zero idle VRAM** — lazy-loads only when a transcription runs, serializes GPU jobs behind a single lock, auto-unloads after idle timeout (`180s` default), includes a manual **Unload GPU** button, and unloads cleanly on server shutdown.
  - **Tuned for English accuracy** — defaults to `language="en"`, `beam_size=5`, `vad_filter=True` (prevents silence/music hallucinations), `condition_on_previous_text=False` (prevents repeat loops), plus optional custom vocabulary prompt and word-level timestamps.
  - **Interactive Transcript Studio** — read transcripts directly on the website with **Timestamped / Paragraph / SRT / VTT** views, live search & highlighting, clickable timestamps synced to an inline `<audio>` player, one-click copy, and `.txt` / `.srt` / `.vtt` / `.json` downloads.
- **Optional clip trimming** — specify `Start` and `End` timestamps (seconds, `MM:SS`, or `HH:MM:SS`) for MP3, MP4, and transcription.
- **Real-time progress queue** — Server-Sent Events (SSE) with download speed, ETA, byte counts, and cancellation (plus automatic polling fallback).
- **Resilient YouTube extraction** — auto-detects `deno` / `node` / `bun` for `yt-dlp-ejs` challenges and automatically retries with fallback player clients on HTTP `403` errors.
- **Security & hygiene** — strict YouTube URL hostname/ID allowlisting, UUID-isolated temporary directories, no shell execution, security headers (`nosniff`, `DENY`, `no-referrer`), and automatic TTL cleanup.

## Prerequisites

- **Python 3.11+**
- **`ffmpeg` and `ffprobe`** on `PATH`
- **Node.js** (or Deno/Bun) on `PATH` for `yt-dlp-ejs` YouTube challenge solving
- For **GPU transcription:** CUDA-capable GPU (6 GB+ VRAM for `large-v3`), `faster-whisper`, and NVIDIA cuDNN/cuBLAS libraries (auto-loaded from pip `nvidia/*/lib` packages via both `run.sh` and `app/transcriber.py`)

Install core dependencies:

```bash
pip install -r requirements.txt
# Optional for the Transcribe tab:
pip install faster-whisper
```

## Quick Start

```bash
chmod +x run.sh
./run.sh
```

Then open **http://127.0.0.1:8000** in your browser (interactive API docs at **http://127.0.0.1:8000/docs**).

If port `8000` is already in use:

```bash
PORT=8765 ./run.sh
```

## API Overview

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/health` | `GET` | Server, `yt-dlp`, `ffmpeg`, and GPU status |
| `/api/info` | `POST` | Fetch YouTube metadata & available resolutions |
| `/api/jobs` | `POST` / `GET` | Create or list MP3/MP4 conversion jobs |
| `/api/jobs/{id}` | `GET` / `DELETE` | Inspect or remove a conversion job |
| `/api/jobs/{id}/events` | `GET` | Live SSE progress stream |
| `/api/jobs/{id}/cancel` | `POST` | Cancel an active conversion |
| `/api/jobs/{id}/file` | `GET` | Download file (`?inline=1` for browser preview) |
| `/api/transcriptions/status` | `GET` | Live CUDA/VRAM & Whisper model state |
| `/api/transcriptions/unload` | `POST` | Immediately unload Whisper model from VRAM |
| `/api/transcriptions` | `POST` / `GET` | Create or list transcription jobs |
| `/api/transcriptions/{id}` | `GET` / `DELETE` | Full transcript with segments, or delete |
| `/api/transcriptions/{id}/events` | `GET` | Live SSE transcription progress stream |
| `/api/transcriptions/{id}/cancel` | `POST` | Cancel an active transcription |
| `/api/transcriptions/{id}/audio` | `GET` | Range-enabled audio stream for synced playback |
| `/api/transcriptions/{id}/export` | `GET` | Export as `?format=txt\|srt\|vtt\|json` |

## Configuration (Environment Variables)

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Bind host for `run.sh` |
| `PORT` | `8000` | Bind port for `run.sh` |
| `YT_CONVERTER_DOWNLOAD_DIR` | `./downloads` | Temporary output directory |
| `YT_CONVERTER_MAX_WORKERS` | `3` | Concurrent MP3/MP4 conversions |
| `YT_CONVERTER_MAX_ACTIVE_JOBS` | `20` | Maximum queued/active conversions |
| `YT_CONVERTER_MAX_DURATION_SECONDS` | `7200` | Max video length (seconds) |
| `YT_CONVERTER_JOB_TTL_SECONDS` | `3600` | File retention before cleanup |
| `YT_CONVERTER_WHISPER_MODEL` | `large-v3` | `faster-whisper` model name |
| `YT_CONVERTER_WHISPER_COMPUTE_TYPE` | `int8_float16` | Default GPU precision |
| `YT_CONVERTER_WHISPER_IDLE_UNLOAD` | `180` | Idle seconds before auto-unloading GPU |
| `YT_CONVERTER_MAX_TRANSCRIPTIONS` | `10` | Maximum queued/active transcriptions |

## Project Structure

```text
.
├── app/
│   ├── config.py        # Environment-backed settings
│   ├── validation.py    # YouTube URL allowlist, filename & timestamp helpers
│   ├── schemas.py       # Pydantic V2 schemas
│   ├── converter.py     # yt-dlp metadata, MP3/MP4 conversion & ffmpeg trim
│   ├── jobs.py          # Conversion job queue & SSE pub/sub
│   ├── transcriber.py   # Lazy CUDA Whisper large-v3 runtime, exports & job queue
│   └── main.py          # FastAPI routes, security headers & static hosting
├── static/
│   ├── index.html       # UI (MP3, MP4, Transcribe tabs + Transcript studio)
│   ├── styles.css       # Dark studio theme & responsive layout
│   └── app.js           # Safe DOM rendering, SSE client, synced audio viewer
├── tests/
│   ├── test_validation.py
│   ├── test_api.py
│   └── test_transcription.py
├── requirements.txt
└── run.sh
```

## Tests

```bash
python3 -m pytest -v
node --check static/app.js
```

> **Note:** Only download or transcribe content you own or have explicit permission to save, and comply with YouTube's terms of service and applicable copyright laws.
