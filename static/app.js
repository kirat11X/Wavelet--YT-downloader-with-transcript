const YOUTUBE_HOSTS = new Set([
  "youtube.com",
  "www.youtube.com",
  "m.youtube.com",
  "music.youtube.com",
  "youtube-nocookie.com",
  "www.youtube-nocookie.com",
  "youtu.be",
  "www.youtu.be",
]);

const THUMB_HOSTS = new Set([
  "i.ytimg.com",
  "i1.ytimg.com",
  "i2.ytimg.com",
  "i3.ytimg.com",
  "i4.ytimg.com",
  "i9.ytimg.com",
  "img.youtube.com",
]);

const VIDEO_ID_RE = /^[A-Za-z0-9_-]{11}$/;
const TERMINAL_STATUSES = new Set(["completed", "failed", "cancelled"]);

const state = {
  format: "mp3",
  previewInfo: null,
  jobs: new Map(),
  streams: new Map(),
  pollers: new Map(),
  lastJobSpecs: new Map(),
  transcripts: new Map(),
  transcriptStreams: new Map(),
  transcriptPollers: new Map(),
  lastTranscriptSpecs: new Map(),
  activeTranscriptId: null,
  viewerMode: "timestamped",
  gpuStatus: null,
  isFetchingInfo: false,
  isSubmitting: false,
};

const el = {
  engineDot: document.getElementById("engine-dot"),
  engineLabel: document.getElementById("engine-label"),
  footerMeta: document.getElementById("footer-meta"),
  mobileMenuBtn: document.getElementById("mobile-menu-btn"),
  mobileDrawer: document.getElementById("mobile-drawer"),
  tabMp3: document.getElementById("tab-mp3"),
  tabMp4: document.getElementById("tab-mp4"),
  tabTranscribe: document.getElementById("tab-transcribe"),
  form: document.getElementById("converter-form"),
  urlRow: document.getElementById("url-row"),
  urlInput: document.getElementById("url-input"),
  clearBtn: document.getElementById("clear-btn"),
  pasteBtn: document.getElementById("paste-btn"),
  fetchBtn: document.getElementById("fetch-btn"),
  urlFeedback: document.getElementById("url-feedback"),
  videoPreview: document.getElementById("video-preview"),
  previewThumb: document.getElementById("preview-thumb"),
  previewDuration: document.getElementById("preview-duration"),
  previewBadges: document.getElementById("preview-badges"),
  previewTitle: document.getElementById("preview-title"),
  previewSub: document.getElementById("preview-sub"),
  previewDismiss: document.getElementById("preview-dismiss"),
  optionsMp3: document.getElementById("options-mp3"),
  optionsMp4: document.getElementById("options-mp4"),
  optionsTranscribe: document.getElementById("options-transcribe"),
  gpuDot: document.getElementById("gpu-dot"),
  gpuSummary: document.getElementById("gpu-summary"),
  unloadGpuBtn: document.getElementById("unload-gpu-btn"),
  languageSelect: document.getElementById("language-select"),
  initialPrompt: document.getElementById("initial-prompt"),
  vadFilter: document.getElementById("vad-filter"),
  wordTimestamps: document.getElementById("word-timestamps"),
  metadataToggleWrap: document.getElementById("metadata-toggle-wrap"),
  embedMetadata: document.getElementById("embed-metadata"),
  metadataLabel: document.getElementById("metadata-label"),
  trimToggle: document.getElementById("trim-toggle"),
  trimDrawer: document.getElementById("trim-drawer"),
  startTime: document.getElementById("start-time"),
  endTime: document.getElementById("end-time"),
  selectionSummary: document.getElementById("selection-summary"),
  convertBtn: document.getElementById("convert-btn"),
  convertLabel: document.getElementById("convert-label"),
  queueCount: document.getElementById("queue-count"),
  clearFinishedBtn: document.getElementById("clear-finished-btn"),
  queueList: document.getElementById("queue-list"),
  emptyQueue: document.getElementById("empty-queue"),
  transcriptCount: document.getElementById("transcript-count"),
  clearTranscriptsBtn: document.getElementById("clear-transcripts-btn"),
  transcriptList: document.getElementById("transcript-list"),
  emptyTranscripts: document.getElementById("empty-transcripts"),
  transcriptViewer: document.getElementById("transcript-viewer"),
  viewerTitle: document.getElementById("viewer-title"),
  viewerMeta: document.getElementById("viewer-meta"),
  viewerCopyPlain: document.getElementById("viewer-copy-plain"),
  viewerCopyTs: document.getElementById("viewer-copy-ts"),
  viewerDlTxt: document.getElementById("viewer-dl-txt"),
  viewerDlSrt: document.getElementById("viewer-dl-srt"),
  viewerDlVtt: document.getElementById("viewer-dl-vtt"),
  viewerDlJson: document.getElementById("viewer-dl-json"),
  viewerCloseBtn: document.getElementById("viewer-close-btn"),
  viewerAudioBar: document.getElementById("viewer-audio-bar"),
  viewerAudio: document.getElementById("viewer-audio"),
  viewerSearch: document.getElementById("viewer-search"),
  viewerSearchCount: document.getElementById("viewer-search-count"),
  viewerContent: document.getElementById("viewer-content"),
  previewModal: document.getElementById("preview-modal"),
  modalTitle: document.getElementById("modal-title"),
  modalSubtitle: document.getElementById("modal-subtitle"),
  modalBody: document.getElementById("modal-body"),
  modalCloseBtn: document.getElementById("modal-close-btn"),
  modalDownloadLink: document.getElementById("modal-download-link"),
  toastRegion: document.getElementById("toast-region"),
};

function safeThumbnailUrl(url) {
  if (!url) return null;
  try {
    const parsed = new URL(url);
    if (parsed.protocol === "https:" && THUMB_HOSTS.has(parsed.hostname.toLowerCase())) {
      return parsed.href;
    }
  } catch {
    return null;
  }
  return null;
}

function parseYouTubeId(raw) {
  if (!raw) return null;
  let candidate = raw.trim();
  if (!candidate) return null;
  if (!/^https?:\/\//i.test(candidate)) {
    if (candidate.includes("://")) return null;
    candidate = `https://${candidate}`;
  }
  let parsed;
  try {
    parsed = new URL(candidate);
  } catch {
    return null;
  }
  const host = parsed.hostname.toLowerCase().replace(/\.$/, "");
  if (!YOUTUBE_HOSTS.has(host)) return null;
  const segments = parsed.pathname.split("/").filter(Boolean);
  let id = null;
  if (host === "youtu.be" || host === "www.youtu.be") {
    id = segments[0] || null;
  } else if (segments.length === 0 || (segments.length === 1 && segments[0] === "watch")) {
    id = parsed.searchParams.get("v");
  } else if (segments.length >= 2 && ["shorts", "embed", "live", "v"].includes(segments[0])) {
    id = segments[1];
  }
  return id && VIDEO_ID_RE.test(id) ? id : null;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${value.toFixed(value >= 10 || idx === 0 ? 0 : 1)} ${units[idx]}`;
}

function formatEta(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return mins > 0 ? `${mins}m ${String(secs).padStart(2, "0")}s` : `${secs}s`;
}

function formatViews(count) {
  if (!Number.isFinite(count)) return null;
  return new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 }).format(count) + " views";
}

function showToast(message, variant = "default") {
  const node = document.createElement("div");
  node.className = `toast${variant === "error" ? " is-error" : variant === "success" ? " is-success" : ""}`;
  node.textContent = message;
  el.toastRegion.appendChild(node);
  window.setTimeout(() => {
    node.remove();
  }, 3600);
}

function setFeedback(text, kind = "neutral") {
  el.urlFeedback.textContent = text;
  el.urlFeedback.className = `form-feedback${kind === "error" ? " is-error" : kind === "ok" ? " is-ok" : ""}`;
}

function getSelectedValue(name, fallback) {
  const checked = el.form.querySelector(`input[name="${name}"]:checked`);
  return checked ? checked.value : fallback;
}

function syncRadioVisuals() {
  el.form.querySelectorAll(".choice-chip").forEach((chip) => {
    const input = chip.querySelector("input");
    chip.classList.toggle("is-selected", Boolean(input && input.checked));
  });
  el.form.querySelectorAll(".seg-item").forEach((item) => {
    const input = item.querySelector("input");
    item.classList.toggle("is-selected", Boolean(input && input.checked));
  });
}

function updateSummary() {
  const embed = el.embedMetadata.checked;
  if (state.format === "mp3") {
    const q = getSelectedValue("audio_quality", "192");
    const qLabel = q === "vbr0" ? "VBR 0" : `${q} kbps`;
    el.selectionSummary.textContent = `MP3 · ${qLabel}${embed ? " · Cover art & ID3 tags" : " · No metadata"}`;
    el.convertLabel.textContent = "Convert to MP3";
    el.metadataLabel.textContent = "Embed cover art & ID3 tags";
    el.metadataToggleWrap.hidden = false;
  } else if (state.format === "mp4") {
    const q = getSelectedValue("video_quality", "1080");
    const codec = getSelectedValue("video_codec", "compatible");
    const resLabel = q === "best" ? "Best available" : `${q}p`;
    const codecLabel = codec === "compatible" ? "H.264" : "Best codec";
    el.selectionSummary.textContent = `MP4 · ${resLabel} · ${codecLabel}${embed ? " · Metadata" : ""}`;
    el.convertLabel.textContent = "Convert to MP4";
    el.metadataLabel.textContent = "Embed video metadata tags";
    el.metadataToggleWrap.hidden = false;
  } else {
    const ct = getSelectedValue("compute_type", "int8_float16");
    const lang = el.languageSelect ? el.languageSelect.value : "en";
    const vad = el.vadFilter && el.vadFilter.checked ? " · VAD" : "";
    const wt = el.wordTimestamps && el.wordTimestamps.checked ? " · Word timing" : "";
    el.selectionSummary.textContent = `Whisper large-v3 · ${ct} · ${lang.toUpperCase()}${vad}${wt}`;
    el.convertLabel.textContent = "Transcribe with large-v3";
    el.metadataToggleWrap.hidden = true;
  }
}

function setFormat(format) {
  state.format = format;
  const isMp3 = format === "mp3";
  const isMp4 = format === "mp4";
  const isTr = format === "transcribe";
  el.tabMp3.classList.toggle("is-active", isMp3);
  el.tabMp3.setAttribute("aria-selected", String(isMp3));
  el.tabMp4.classList.toggle("is-active", isMp4);
  el.tabMp4.setAttribute("aria-selected", String(isMp4));
  el.tabTranscribe.classList.toggle("is-active", isTr);
  el.tabTranscribe.setAttribute("aria-selected", String(isTr));
  el.optionsMp3.hidden = !isMp3;
  el.optionsMp4.hidden = !isMp4;
  el.optionsTranscribe.hidden = !isTr;
  updateSummary();
  if (isTr) {
    fetchGpuStatus();
  }
}

function updateUrlValidationUI() {
  const raw = el.urlInput.value.trim();
  el.clearBtn.hidden = raw.length === 0;
  if (!raw) {
    el.urlRow.classList.remove("is-error", "is-valid");
    setFeedback("");
    return;
  }
  const id = parseYouTubeId(raw);
  if (id) {
    el.urlRow.classList.add("is-valid");
    el.urlRow.classList.remove("is-error");
    if (state.previewInfo && state.previewInfo.video_id !== id) {
      clearPreview();
    }
    setFeedback("Valid YouTube link detected. Fetch info or click Convert.", "ok");
  } else {
    el.urlRow.classList.add("is-error");
    el.urlRow.classList.remove("is-valid");
    setFeedback("Enter a single YouTube video, Shorts, or youtu.be link.", "error");
  }
}

function clearPreview() {
  state.previewInfo = null;
  el.videoPreview.hidden = true;
  el.previewThumb.removeAttribute("src");
  el.previewBadges.replaceChildren();
  el.previewTitle.textContent = "";
  el.previewSub.textContent = "";
}

function renderPreview(info) {
  state.previewInfo = info;
  const thumb = safeThumbnailUrl(info.thumbnail_url);
  if (thumb) {
    el.previewThumb.src = thumb;
    el.previewThumb.alt = info.title;
  } else {
    el.previewThumb.removeAttribute("src");
    el.previewThumb.alt = "";
  }
  el.previewDuration.textContent = info.duration_label || "Video";
  el.previewTitle.textContent = info.title;

  const metaParts = [info.channel];
  const views = formatViews(info.view_count);
  if (views) metaParts.push(views);
  if (info.upload_date) metaParts.push(info.upload_date);
  el.previewSub.textContent = metaParts.join(" · ");

  el.previewBadges.replaceChildren();
  if (info.is_live) {
    const liveBadge = document.createElement("span");
    liveBadge.className = "badge badge-red";
    liveBadge.textContent = "Live stream (not downloadable yet)";
    el.previewBadges.appendChild(liveBadge);
  } else if (Array.isArray(info.available_heights) && info.available_heights.length > 0) {
    const topHeight = info.available_heights[0];
    const badge = document.createElement("span");
    badge.className = "badge badge-neutral";
    badge.textContent = `Up to ${topHeight}p`;
    el.previewBadges.appendChild(badge);
  }
  const idBadge = document.createElement("span");
  idBadge.className = "badge badge-neutral";
  idBadge.textContent = info.video_id;
  el.previewBadges.appendChild(idBadge);

  el.videoPreview.hidden = false;
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data.ffmpeg_available) {
      el.engineDot.className = "status-dot is-ok";
      el.engineLabel.textContent = "Engine ready";
    } else {
      el.engineDot.className = "status-dot is-warn";
      el.engineLabel.textContent = "ffmpeg missing";
    }
    if (data.gpu) {
      renderGpuStatus(data.gpu);
    }
    el.footerMeta.textContent = `yt-dlp ${data.yt_dlp_version} · ffmpeg ${data.ffmpeg_available ? "ready" : "missing"} · Whisper ${data.gpu ? data.gpu.model_name : "off"} · max ${Math.round(data.max_duration_seconds / 60)} min`;
  } catch {
    el.engineDot.className = "status-dot is-err";
    el.engineLabel.textContent = "Server offline";
    el.footerMeta.textContent = "Backend unreachable — start the server with ./run.sh";
  }
}

function renderGpuStatus(gpu) {
  state.gpuStatus = gpu;
  if (!el.gpuSummary || !el.gpuDot) return;
  if (gpu.cuda_available) {
    const vramText = gpu.vram_total_mb
      ? `${(gpu.vram_free_mb / 1024).toFixed(1)} / ${(gpu.vram_total_mb / 1024).toFixed(1)} GB VRAM free`
      : "CUDA ready";
    const cacheText = gpu.model_cached ? `${gpu.model_name} cached` : `${gpu.model_name} downloads on first run`;
    const loadText = gpu.model_loaded
      ? `Loaded (${gpu.loaded_compute_type})`
      : `Idle (0 MB used · auto-unloads after ${Math.round(gpu.idle_unload_seconds / 60)}m)`;
    el.gpuDot.className = `status-dot ${gpu.model_loaded ? "is-ok" : "is-warn"}`;
    el.gpuSummary.textContent = `${gpu.device_name} · ${vramText} · ${cacheText} · ${loadText}`;
    el.unloadGpuBtn.hidden = !gpu.model_loaded;
  } else {
    el.gpuDot.className = "status-dot is-warn";
    el.gpuSummary.textContent = `CPU mode (int8) · ${gpu.model_name} · CUDA GPU not detected`;
    el.unloadGpuBtn.hidden = !gpu.model_loaded;
  }
}

async function fetchGpuStatus() {
  try {
    const res = await fetch("/api/transcriptions/status");
    if (!res.ok) return;
    renderGpuStatus(await res.json());
  } catch {
    // ignore
  }
}

async function handleUnloadGpu() {
  try {
    const res = await fetch("/api/transcriptions/unload", { method: "POST" });
    if (!res.ok) return;
    const data = await res.json();
    if (data.gpu) renderGpuStatus(data.gpu);
    showToast(data.unloaded ? "Unloaded Whisper model — GPU VRAM freed." : "Model is already idle or busy.", data.unloaded ? "success" : "default");
  } catch {
    showToast("Could not unload model.", "error");
  }
}

async function extractErrorMessage(res) {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail) && body.detail[0]?.msg) {
      return body.detail[0].msg.replace(/^Value error,\s*/i, "");
    }
  } catch {
    // ignore JSON errors
  }
  return `Request failed (HTTP ${res.status}).`;
}

async function handleFetchInfo() {
  const raw = el.urlInput.value.trim();
  if (!parseYouTubeId(raw)) {
    updateUrlValidationUI();
    el.urlInput.focus();
    return;
  }
  if (state.isFetchingInfo) return;
  state.isFetchingInfo = true;
  el.fetchBtn.disabled = true;
  el.fetchBtn.textContent = "Fetching…";
  setFeedback("Fetching video metadata from YouTube…");

  try {
    const res = await fetch("/api/info", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: raw }),
    });
    if (!res.ok) {
      const msg = await extractErrorMessage(res);
      setFeedback(msg, "error");
      showToast(msg, "error");
      return;
    }
    const info = await res.json();
    renderPreview(info);
    setFeedback("Metadata loaded. Ready to convert.", "ok");
  } catch {
    setFeedback("Could not reach the converter server.", "error");
    showToast("Network error while fetching video info.", "error");
  } finally {
    state.isFetchingInfo = false;
    el.fetchBtn.disabled = false;
    el.fetchBtn.textContent = "Fetch info";
  }
}

async function handleSubmit(event) {
  event.preventDefault();
  const raw = el.urlInput.value.trim();
  if (!parseYouTubeId(raw)) {
    updateUrlValidationUI();
    el.urlInput.focus();
    showToast("Paste a valid YouTube URL first.", "error");
    return;
  }
  if (state.isSubmitting) return;

  if (state.format === "transcribe") {
    const trPayload = {
      url: raw,
      language: el.languageSelect.value || "en",
      compute_type: getSelectedValue("compute_type", "int8_float16"),
      beam_size: 5,
      vad_filter: el.vadFilter.checked,
      word_timestamps: el.wordTimestamps.checked,
      initial_prompt: el.initialPrompt.value.trim() || null,
      start_time: el.startTime.value.trim() || null,
      end_time: el.endTime.value.trim() || null,
    };
    state.isSubmitting = true;
    el.convertBtn.disabled = true;
    try {
      const res = await fetch("/api/transcriptions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(trPayload),
      });
      if (!res.ok) {
        const msg = await extractErrorMessage(res);
        setFeedback(msg, "error");
        showToast(msg, "error");
        return;
      }
      const tr = await res.json();
      state.lastTranscriptSpecs.set(tr.id, trPayload);
      upsertTranscript(tr);
      watchTranscript(tr.id);
      showToast("Queued Whisper large-v3 transcription.", "success");
      document.getElementById("transcripts").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch {
      showToast("Could not reach the transcription server.", "error");
    } finally {
      state.isSubmitting = false;
      el.convertBtn.disabled = false;
    }
    return;
  }

  const payload = {
    url: raw,
    format: state.format,
    audio_quality: getSelectedValue("audio_quality", "192"),
    video_quality: getSelectedValue("video_quality", "1080"),
    video_codec: getSelectedValue("video_codec", "compatible"),
    embed_metadata: el.embedMetadata.checked,
    start_time: el.startTime.value.trim() || null,
    end_time: el.endTime.value.trim() || null,
  };

  state.isSubmitting = true;
  el.convertBtn.disabled = true;
  try {
    const res = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const msg = await extractErrorMessage(res);
      setFeedback(msg, "error");
      showToast(msg, "error");
      return;
    }
    const job = await res.json();
    state.lastJobSpecs.set(job.id, payload);
    upsertJob(job);
    watchJob(job.id);
    showToast(`Added ${job.format.toUpperCase()} conversion to queue.`, "success");
    document.getElementById("queue").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch {
    showToast("Could not reach the converter server.", "error");
  } finally {
    state.isSubmitting = false;
    el.convertBtn.disabled = false;
  }
}

function stopWatching(jobId) {
  const es = state.streams.get(jobId);
  if (es) {
    es.close();
    state.streams.delete(jobId);
  }
  const timer = state.pollers.get(jobId);
  if (timer) {
    window.clearInterval(timer);
    state.pollers.delete(jobId);
  }
}

function startPolling(jobId) {
  if (state.pollers.has(jobId)) return;
  const timer = window.setInterval(async () => {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      if (res.status === 404) {
        stopWatching(jobId);
        state.jobs.delete(jobId);
        renderQueue();
        return;
      }
      if (!res.ok) return;
      const job = await res.json();
      upsertJob(job);
      if (TERMINAL_STATUSES.has(job.status)) {
        stopWatching(jobId);
      }
    } catch {
      // retry next interval
    }
  }, 1500);
  state.pollers.set(jobId, timer);
}

function watchJob(jobId) {
  if (state.streams.has(jobId)) return;
  if (typeof EventSource === "undefined") {
    startPolling(jobId);
    return;
  }
  const es = new EventSource(`/api/jobs/${jobId}/events`);
  state.streams.set(jobId, es);
  es.onmessage = (evt) => {
    try {
      const job = JSON.parse(evt.data);
      const prev = state.jobs.get(job.id);
      upsertJob(job);
      if (TERMINAL_STATUSES.has(job.status)) {
        stopWatching(job.id);
        if (prev && !TERMINAL_STATUSES.has(prev.status)) {
          if (job.status === "completed") {
            showToast(`Ready: ${job.filename || job.title}`, "success");
          } else if (job.status === "failed") {
            showToast(job.error || "Conversion failed.", "error");
          }
        }
      }
    } catch {
      // ignore malformed frame
    }
  };
  es.onerror = () => {
    es.close();
    state.streams.delete(jobId);
    const current = state.jobs.get(jobId);
    if (current && !TERMINAL_STATUSES.has(current.status)) {
      startPolling(jobId);
    }
  };
}

function upsertJob(job) {
  state.jobs.set(job.id, job);
  renderQueue();
}

function statusBadgeMeta(status) {
  switch (status) {
    case "queued":
      return { cls: "badge-yellow", label: "Queued" };
    case "downloading":
      return { cls: "badge-blue", label: "Downloading" };
    case "converting":
      return { cls: "badge-blue", label: "Converting" };
    case "completed":
      return { cls: "badge-green", label: "Ready" };
    case "failed":
      return { cls: "badge-red", label: "Failed" };
    case "cancelled":
      return { cls: "badge-neutral", label: "Cancelled" };
    default:
      return { cls: "badge-neutral", label: status };
  }
}

function createJobCard(job) {
  const card = document.createElement("article");
  card.className = "job-card";
  card.dataset.jobId = job.id;

  // Thumbnail
  const thumbWrap = document.createElement("div");
  thumbWrap.className = "job-thumb";
  const thumbUrl = safeThumbnailUrl(job.thumbnail_url);
  if (thumbUrl) {
    const img = document.createElement("img");
    img.src = thumbUrl;
    img.alt = "";
    img.loading = "lazy";
    thumbWrap.appendChild(img);
  } else {
    thumbWrap.textContent = job.format.toUpperCase();
  }

  // Main column
  const main = document.createElement("div");
  main.className = "job-main";

  const topRow = document.createElement("div");
  topRow.className = "job-top-row";

  const fmtBadge = document.createElement("span");
  fmtBadge.className = `badge ${job.format === "mp3" ? "badge-yellow" : "badge-red"}`;
  fmtBadge.textContent = job.format.toUpperCase();

  const statusMeta = statusBadgeMeta(job.status);
  const stBadge = document.createElement("span");
  stBadge.className = `badge ${statusMeta.cls}`;
  stBadge.textContent = statusMeta.label;

  const qSpan = document.createElement("span");
  qSpan.className = "badge badge-neutral";
  qSpan.textContent = job.quality_label;

  topRow.append(fmtBadge, stBadge, qSpan);

  const title = document.createElement("h3");
  title.className = "job-title";
  title.textContent = job.title;

  const sub = document.createElement("div");
  sub.className = "job-sub";
  const parts = [job.stage_label];
  if (job.status === "downloading" || job.status === "converting") {
    parts.push(`${Math.round(job.progress)}%`);
    if (job.speed_bps) parts.push(`${formatBytes(job.speed_bps)}/s`);
    if (job.eta_seconds !== null && job.eta_seconds !== undefined) parts.push(`ETA ${formatEta(job.eta_seconds)}`);
    if (job.downloaded_bytes && job.total_bytes) {
      parts.push(`${formatBytes(job.downloaded_bytes)} / ${formatBytes(job.total_bytes)}`);
    }
  } else if (job.status === "completed") {
    if (job.file_size_bytes) parts.push(formatBytes(job.file_size_bytes));
    if (job.filename) parts.push(job.filename);
  }
  if (job.start_seconds !== null || job.end_seconds !== null) {
    parts.push(`Trimmed ${job.start_seconds ?? 0}s–${job.end_seconds ?? "end"}`);
  }
  parts.forEach((p) => {
    const s = document.createElement("span");
    s.textContent = p;
    sub.appendChild(s);
  });

  const track = document.createElement("div");
  track.className = "progress-track";
  const fill = document.createElement("div");
  const isActive = job.status === "downloading" || job.status === "converting" || job.status === "queued";
  fill.className = `progress-fill${job.status === "completed" ? " is-done" : job.status === "failed" ? " is-error" : isActive ? " is-active" : ""}`;
  fill.style.width = `${Math.max(0, Math.min(100, job.progress || 0))}%`;
  track.appendChild(fill);

  main.append(topRow, title, sub, track);

  if (job.error) {
    const err = document.createElement("p");
    err.className = "job-error";
    err.textContent = job.error;
    main.appendChild(err);
  }

  // Actions
  const actions = document.createElement("div");
  actions.className = "job-actions";

  if (!TERMINAL_STATUSES.has(job.status)) {
    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "btn btn-danger btn-sm";
    cancelBtn.textContent = "Cancel";
    cancelBtn.addEventListener("click", () => handleCancelJob(job.id));
    actions.appendChild(cancelBtn);
  } else {
    if (job.status === "completed" && job.download_url) {
      const previewBtn = document.createElement("button");
      previewBtn.type = "button";
      previewBtn.className = "btn btn-outline btn-sm";
      previewBtn.textContent = "Preview";
      previewBtn.addEventListener("click", () => openPreviewModal(job));

      const dlLink = document.createElement("a");
      dlLink.className = "btn btn-primary btn-sm";
      dlLink.href = job.download_url;
      dlLink.download = job.filename || `download.${job.format}`;
      dlLink.textContent = `Download ${job.format.toUpperCase()}`;

      actions.append(previewBtn, dlLink);
    }
    if ((job.status === "failed" || job.status === "cancelled") && state.lastJobSpecs.has(job.id)) {
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "btn btn-tertiary btn-sm";
      retryBtn.textContent = "Retry";
      retryBtn.addEventListener("click", () => handleRetryJob(job.id));
      actions.appendChild(retryBtn);
    }
    const rmBtn = document.createElement("button");
    rmBtn.type = "button";
    rmBtn.className = "btn btn-outline btn-sm";
    rmBtn.textContent = "Remove";
    rmBtn.addEventListener("click", () => handleDeleteJob(job.id));
    actions.appendChild(rmBtn);
  }

  card.append(thumbWrap, main, actions);
  return card;
}

function renderQueue() {
  const ordered = Array.from(state.jobs.values()).sort(
    (a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()
  );
  el.queueCount.textContent = `${ordered.length} ${ordered.length === 1 ? "job" : "jobs"}`;
  const hasFinished = ordered.some((j) => TERMINAL_STATUSES.has(j.status));
  el.clearFinishedBtn.hidden = !hasFinished;

  el.queueList.replaceChildren();
  if (ordered.length === 0) {
    el.queueList.appendChild(el.emptyQueue);
    el.emptyQueue.hidden = false;
    return;
  }
  ordered.forEach((job) => {
    el.queueList.appendChild(createJobCard(job));
  });
}

async function handleCancelJob(jobId) {
  try {
    const res = await fetch(`/api/jobs/${jobId}/cancel`, { method: "POST" });
    if (res.ok) {
      const job = await res.json();
      stopWatching(jobId);
      upsertJob(job);
      showToast("Conversion cancelled.");
    }
  } catch {
    showToast("Failed to cancel conversion.", "error");
  }
}

async function handleDeleteJob(jobId) {
  try {
    const res = await fetch(`/api/jobs/${jobId}`, { method: "DELETE" });
    if (res.ok || res.status === 404) {
      stopWatching(jobId);
      state.jobs.delete(jobId);
      state.lastJobSpecs.delete(jobId);
      renderQueue();
    }
  } catch {
    showToast("Failed to remove job.", "error");
  }
}

async function handleRetryJob(jobId) {
  const payload = state.lastJobSpecs.get(jobId);
  if (!payload) return;
  try {
    const res = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      showToast(await extractErrorMessage(res), "error");
      return;
    }
    const newJob = await res.json();
    state.lastJobSpecs.set(newJob.id, payload);
    upsertJob(newJob);
    watchJob(newJob.id);
    showToast("Retrying conversion…");
  } catch {
    showToast("Network error while retrying.", "error");
  }
}

async function handleClearFinished() {
  const finishedIds = Array.from(state.jobs.values())
    .filter((j) => TERMINAL_STATUSES.has(j.status))
    .map((j) => j.id);
  await Promise.all(finishedIds.map((id) => handleDeleteJob(id)));
}

function openPreviewModal(job) {
  el.modalTitle.textContent = job.title;
  el.modalSubtitle.textContent = `${job.quality_label}${job.file_size_bytes ? ` · ${formatBytes(job.file_size_bytes)}` : ""}`;
  el.modalDownloadLink.href = job.download_url;
  el.modalDownloadLink.download = job.filename || `download.${job.format}`;

  el.modalBody.replaceChildren();
  const media = document.createElement(job.format === "mp3" ? "audio" : "video");
  media.controls = true;
  media.src = job.preview_url;
  if (job.format === "mp4") {
    media.playsInline = true;
  }
  el.modalBody.appendChild(media);
  el.previewModal.hidden = false;
  media.play().catch(() => {});
}

function closePreviewModal() {
  const media = el.modalBody.querySelector("audio, video");
  if (media) {
    media.pause();
    media.removeAttribute("src");
    media.load();
  }
  el.modalBody.replaceChildren();
  el.previewModal.hidden = true;
}

async function loadExistingJobs() {
  try {
    const res = await fetch("/api/jobs");
    if (!res.ok) return;
    const jobs = await res.json();
    jobs.forEach((job) => {
      state.jobs.set(job.id, job);
      if (!TERMINAL_STATUSES.has(job.status)) {
        watchJob(job.id);
      }
    });
    renderQueue();
  } catch {
    // ignore on initial load
  }
}

function bindEvents() {
  el.mobileMenuBtn.addEventListener("click", () => {
    const nextOpen = el.mobileDrawer.hidden;
    el.mobileDrawer.hidden = !nextOpen;
    el.mobileMenuBtn.setAttribute("aria-expanded", String(nextOpen));
  });
  el.mobileDrawer.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      el.mobileDrawer.hidden = true;
      el.mobileMenuBtn.setAttribute("aria-expanded", "false");
    });
  });

  el.tabMp3.addEventListener("click", () => setFormat("mp3"));
  el.tabMp4.addEventListener("click", () => setFormat("mp4"));
  el.tabTranscribe.addEventListener("click", () => setFormat("transcribe"));
  el.unloadGpuBtn.addEventListener("click", handleUnloadGpu);
  el.languageSelect.addEventListener("change", updateSummary);
  el.clearTranscriptsBtn.addEventListener("click", handleClearTranscripts);
  el.viewerCloseBtn.addEventListener("click", closeTranscriptViewer);
  el.viewerCopyPlain.addEventListener("click", () => copyActiveTranscript(false));
  el.viewerCopyTs.addEventListener("click", () => copyActiveTranscript(true));
  el.viewerSearch.addEventListener("input", renderViewerContent);
  document.querySelectorAll(".viewer-tabs .pill-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.viewerMode = btn.dataset.view;
      document.querySelectorAll(".viewer-tabs .pill-tab").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderViewerContent();
    });
  });
  el.viewerAudio.addEventListener("timeupdate", highlightActiveSegment);

  el.urlInput.addEventListener("input", updateUrlValidationUI);
  el.urlInput.addEventListener("keydown", (evt) => {
    if (evt.key === "Enter" && !evt.shiftKey && !evt.ctrlKey && !evt.metaKey) {
      evt.preventDefault();
      if (!state.previewInfo) {
        handleFetchInfo();
      } else {
        el.form.requestSubmit();
      }
    }
  });

  el.clearBtn.addEventListener("click", () => {
    el.urlInput.value = "";
    clearPreview();
    updateUrlValidationUI();
    el.urlInput.focus();
  });

  el.pasteBtn.addEventListener("click", async () => {
    if (!navigator.clipboard || !navigator.clipboard.readText) {
      showToast("Clipboard access unavailable — press Ctrl+V inside the box.", "error");
      el.urlInput.focus();
      return;
    }
    try {
      const text = await navigator.clipboard.readText();
      if (text) {
        el.urlInput.value = text.trim();
        updateUrlValidationUI();
        if (parseYouTubeId(text)) {
          handleFetchInfo();
        }
      }
    } catch {
      showToast("Allow clipboard permission or paste directly with Ctrl+V.", "error");
    }
  });

  el.fetchBtn.addEventListener("click", handleFetchInfo);
  el.previewDismiss.addEventListener("click", clearPreview);

  el.form.addEventListener("change", (evt) => {
    if (evt.target instanceof HTMLInputElement && (evt.target.type === "radio" || evt.target.type === "checkbox")) {
      syncRadioVisuals();
      updateSummary();
    }
  });

  el.trimToggle.addEventListener("click", () => {
    const nextOpen = el.trimDrawer.hidden;
    el.trimDrawer.hidden = !nextOpen;
    el.trimToggle.setAttribute("aria-expanded", String(nextOpen));
  });

  el.form.addEventListener("submit", handleSubmit);
  el.clearFinishedBtn.addEventListener("click", handleClearFinished);

  el.modalCloseBtn.addEventListener("click", closePreviewModal);
  el.previewModal.addEventListener("click", (evt) => {
    if (evt.target === el.previewModal) {
      closePreviewModal();
    }
  });
  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape" && !el.previewModal.hidden) {
      closePreviewModal();
    }
  });
}

// Init
syncRadioVisuals();
updateSummary();
bindEvents();
fetchHealth();
loadExistingJobs();
loadExistingTranscripts();

/* ================= Transcript Studio ================= */

function formatClock(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "00:00";
  const total = Math.floor(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) {
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatSrtTs(seconds) {
  const msTotal = Math.max(0, Math.round((Number(seconds) || 0) * 1000));
  const h = Math.floor(msTotal / 3600000);
  const m = Math.floor((msTotal % 3600000) / 60000);
  const s = Math.floor((msTotal % 60000) / 1000);
  const ms = msTotal % 1000;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
}

function buildClientSrt(segments) {
  return segments
    .filter((seg) => seg.text && seg.text.trim())
    .map((seg, i) => `${i + 1}\n${formatSrtTs(seg.start)} --> ${formatSrtTs(seg.end)}\n${seg.text.trim()}`)
    .join("\n\n");
}

function buildClientVtt(segments) {
  const blocks = segments
    .filter((seg) => seg.text && seg.text.trim())
    .map((seg) => `${formatSrtTs(seg.start).replace(",", ".")} --> ${formatSrtTs(seg.end).replace(",", ".")}\n${seg.text.trim()}`);
  return ["WEBVTT", ...blocks].join("\n\n");
}

function stopWatchingTranscript(jobId) {
  const es = state.transcriptStreams.get(jobId);
  if (es) {
    es.close();
    state.transcriptStreams.delete(jobId);
  }
  const timer = state.transcriptPollers.get(jobId);
  if (timer) {
    window.clearInterval(timer);
    state.transcriptPollers.delete(jobId);
  }
}

function startPollingTranscript(jobId) {
  if (state.transcriptPollers.has(jobId)) return;
  const timer = window.setInterval(async () => {
    try {
      const res = await fetch(`/api/transcriptions/${jobId}`);
      if (res.status === 404) {
        stopWatchingTranscript(jobId);
        state.transcripts.delete(jobId);
        renderTranscriptList();
        return;
      }
      if (!res.ok) return;
      const tr = await res.json();
      upsertTranscript(tr);
      if (TERMINAL_STATUSES.has(tr.status)) {
        stopWatchingTranscript(jobId);
        fetchGpuStatus();
        if (tr.status === "completed") {
          openTranscriptViewer(tr.id);
        }
      }
    } catch {
      // retry next tick
    }
  }, 1500);
  state.transcriptPollers.set(jobId, timer);
}

function watchTranscript(jobId) {
  if (state.transcriptStreams.has(jobId)) return;
  if (typeof EventSource === "undefined") {
    startPollingTranscript(jobId);
    return;
  }
  const es = new EventSource(`/api/transcriptions/${jobId}/events`);
  state.transcriptStreams.set(jobId, es);
  es.onmessage = (evt) => {
    try {
      const tr = JSON.parse(evt.data);
      const prev = state.transcripts.get(tr.id);
      upsertTranscript(tr);
      if (TERMINAL_STATUSES.has(tr.status)) {
        stopWatchingTranscript(jobId);
        fetchGpuStatus();
        if (prev && !TERMINAL_STATUSES.has(prev.status)) {
          if (tr.status === "completed") {
            showToast(`Transcript ready: ${tr.title}`, "success");
            openTranscriptViewer(tr.id);
          } else if (tr.status === "failed") {
            showToast(tr.error || "Transcription failed.", "error");
          }
        }
      }
    } catch {
      // ignore malformed frame
    }
  };
  es.onerror = () => {
    es.close();
    state.transcriptStreams.delete(jobId);
    const current = state.transcripts.get(jobId);
    if (current && !TERMINAL_STATUSES.has(current.status)) {
      startPollingTranscript(jobId);
    }
  };
}

function upsertTranscript(tr) {
  const existing = state.transcripts.get(tr.id);
  if (existing && (!tr.segments || tr.segments.length === 0) && existing.segments && existing.segments.length > 0 && tr.status === "completed") {
    tr.segments = existing.segments;
    tr.full_text = existing.full_text;
  }
  state.transcripts.set(tr.id, tr);
  renderTranscriptList();
}

function transcriptStatusMeta(status) {
  switch (status) {
    case "queued":
      return { cls: "badge-yellow", label: "Queued" };
    case "downloading":
      return { cls: "badge-blue", label: "Downloading audio" };
    case "loading_model":
      return { cls: "badge-blue", label: "Loading GPU model" };
    case "transcribing":
      return { cls: "badge-blue", label: "Transcribing" };
    case "completed":
      return { cls: "badge-green", label: "Ready" };
    case "failed":
      return { cls: "badge-red", label: "Failed" };
    case "cancelled":
      return { cls: "badge-neutral", label: "Cancelled" };
    default:
      return { cls: "badge-neutral", label: status };
  }
}

function createTranscriptCard(tr) {
  const card = document.createElement("article");
  card.className = "job-card";
  card.dataset.transcriptId = tr.id;

  const thumbWrap = document.createElement("div");
  thumbWrap.className = "job-thumb";
  const thumbUrl = safeThumbnailUrl(tr.thumbnail_url);
  if (thumbUrl) {
    const img = document.createElement("img");
    img.src = thumbUrl;
    img.alt = "";
    img.loading = "lazy";
    thumbWrap.appendChild(img);
  } else {
    thumbWrap.textContent = "TXT";
  }

  const main = document.createElement("div");
  main.className = "job-main";

  const topRow = document.createElement("div");
  topRow.className = "job-top-row";

  const modelBadge = document.createElement("span");
  modelBadge.className = "badge badge-blue";
  modelBadge.textContent = tr.model_name;

  const meta = transcriptStatusMeta(tr.status);
  const stBadge = document.createElement("span");
  stBadge.className = `badge ${meta.cls}`;
  stBadge.textContent = meta.label;

  const ctBadge = document.createElement("span");
  ctBadge.className = "badge badge-neutral";
  ctBadge.textContent = `${tr.compute_type} · ${tr.language_detected || tr.language_requested}`;

  topRow.append(modelBadge, stBadge, ctBadge);

  const title = document.createElement("h3");
  title.className = "job-title";
  title.textContent = tr.title;

  const sub = document.createElement("div");
  sub.className = "job-sub";
  const parts = [tr.stage_label];
  if (!TERMINAL_STATUSES.has(tr.status)) {
    parts.push(`${Math.round(tr.progress || 0)}%`);
  } else if (tr.status === "completed") {
    parts.push(`${tr.word_count.toLocaleString()} words`);
    parts.push(`${tr.segment_count} segments`);
    if (tr.duration_seconds && tr.processing_seconds) {
      parts.push(`${(tr.duration_seconds / tr.processing_seconds).toFixed(1)}× realtime`);
    }
  }
  parts.forEach((p) => {
    const s = document.createElement("span");
    s.textContent = p;
    sub.appendChild(s);
  });

  const track = document.createElement("div");
  track.className = "progress-track";
  const fill = document.createElement("div");
  const isActive = !TERMINAL_STATUSES.has(tr.status);
  fill.className = `progress-fill${tr.status === "completed" ? " is-done" : tr.status === "failed" ? " is-error" : isActive ? " is-active" : ""}`;
  fill.style.width = `${Math.max(0, Math.min(100, tr.progress || 0))}%`;
  track.appendChild(fill);

  main.append(topRow, title, sub, track);
  if (tr.error) {
    const err = document.createElement("p");
    err.className = "job-error";
    err.textContent = tr.error;
    main.appendChild(err);
  }

  const actions = document.createElement("div");
  actions.className = "job-actions";

  if (!TERMINAL_STATUSES.has(tr.status)) {
    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "btn btn-danger btn-sm";
    cancelBtn.textContent = "Cancel";
    cancelBtn.addEventListener("click", () => handleCancelTranscript(tr.id));
    actions.appendChild(cancelBtn);
  } else {
    if (tr.status === "completed") {
      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "btn btn-primary btn-sm";
      openBtn.textContent = "Open transcript";
      openBtn.addEventListener("click", () => openTranscriptViewer(tr.id));
      actions.appendChild(openBtn);
    }
    if ((tr.status === "failed" || tr.status === "cancelled") && state.lastTranscriptSpecs.has(tr.id)) {
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "btn btn-tertiary btn-sm";
      retryBtn.textContent = "Retry";
      retryBtn.addEventListener("click", () => handleRetryTranscript(tr.id));
      actions.appendChild(retryBtn);
    }
    const rmBtn = document.createElement("button");
    rmBtn.type = "button";
    rmBtn.className = "btn btn-outline btn-sm";
    rmBtn.textContent = "Remove";
    rmBtn.addEventListener("click", () => handleDeleteTranscript(tr.id));
    actions.appendChild(rmBtn);
  }

  card.append(thumbWrap, main, actions);
  return card;
}

function renderTranscriptList() {
  const ordered = Array.from(state.transcripts.values()).sort(
    (a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()
  );
  el.transcriptCount.textContent = `${ordered.length} ${ordered.length === 1 ? "transcript" : "transcripts"}`;
  el.clearTranscriptsBtn.hidden = !ordered.some((t) => TERMINAL_STATUSES.has(t.status));

  el.transcriptList.replaceChildren();
  if (ordered.length === 0) {
    el.transcriptList.appendChild(el.emptyTranscripts);
    el.emptyTranscripts.hidden = false;
    return;
  }
  ordered.forEach((tr) => el.transcriptList.appendChild(createTranscriptCard(tr)));
}

function appendHighlightedText(container, text, query) {
  if (!query) {
    container.textContent = text;
    return 0;
  }
  const lower = text.toLowerCase();
  const needle = query.toLowerCase();
  let pos = 0;
  let matches = 0;
  while (pos < text.length) {
    const idx = lower.indexOf(needle, pos);
    if (idx === -1) {
      container.appendChild(document.createTextNode(text.slice(pos)));
      break;
    }
    if (idx > pos) {
      container.appendChild(document.createTextNode(text.slice(pos, idx)));
    }
    const mark = document.createElement("mark");
    mark.className = "hl";
    mark.textContent = text.slice(idx, idx + needle.length);
    container.appendChild(mark);
    matches += 1;
    pos = idx + needle.length;
  }
  return matches;
}

function renderViewerContent() {
  const tr = state.transcripts.get(state.activeTranscriptId);
  if (!tr) return;
  const query = el.viewerSearch.value.trim();
  const segments = tr.segments || [];
  el.viewerContent.replaceChildren();
  let matchCount = 0;

  if (state.viewerMode === "paragraph") {
    const p = document.createElement("p");
    p.className = "viewer-paragraph";
    matchCount = appendHighlightedText(p, tr.full_text || "(No speech detected)", query);
    el.viewerContent.appendChild(p);
  } else if (state.viewerMode === "srt") {
    const pre = document.createElement("pre");
    pre.className = "viewer-raw";
    matchCount = appendHighlightedText(pre, buildClientSrt(segments), query);
    el.viewerContent.appendChild(pre);
  } else if (state.viewerMode === "vtt") {
    const pre = document.createElement("pre");
    pre.className = "viewer-raw";
    matchCount = appendHighlightedText(pre, buildClientVtt(segments), query);
    el.viewerContent.appendChild(pre);
  } else {
    if (segments.length === 0) {
      const empty = document.createElement("p");
      empty.className = "viewer-paragraph";
      empty.textContent = "No speech segments were detected in this clip.";
      el.viewerContent.appendChild(empty);
    } else {
      segments.forEach((seg) => {
        if (query && !seg.text.toLowerCase().includes(query.toLowerCase())) return;
        const row = document.createElement("div");
        row.className = "seg-row";
        row.dataset.start = String(seg.start);
        row.dataset.end = String(seg.end);

        const tsBtn = document.createElement("button");
        tsBtn.type = "button";
        tsBtn.className = "seg-ts";
        tsBtn.textContent = formatClock(seg.start);
        tsBtn.title = `Jump audio to ${formatClock(seg.start)}`;
        tsBtn.addEventListener("click", () => {
          if (el.viewerAudio && el.viewerAudio.src) {
            el.viewerAudio.currentTime = seg.start;
            el.viewerAudio.play().catch(() => {});
          }
        });

        const textP = document.createElement("p");
        textP.className = "seg-text";
        matchCount += appendHighlightedText(textP, seg.text, query);

        row.append(tsBtn, textP);
        el.viewerContent.appendChild(row);
      });
      if (query && el.viewerContent.childElementCount === 0) {
        const none = document.createElement("p");
        none.className = "viewer-paragraph";
        none.textContent = `No segments match "${query}".`;
        el.viewerContent.appendChild(none);
      }
    }
  }

  el.viewerSearchCount.textContent = query ? `${matchCount} match${matchCount === 1 ? "" : "es"}` : "";
}

function highlightActiveSegment() {
  if (state.viewerMode !== "timestamped" || el.transcriptViewer.hidden) return;
  const t = el.viewerAudio.currentTime;
  el.viewerContent.querySelectorAll(".seg-row").forEach((row) => {
    const start = Number(row.dataset.start);
    const end = Number(row.dataset.end);
    row.classList.toggle("is-active", t >= start && t < end);
  });
}

async function openTranscriptViewer(jobId) {
  let tr = state.transcripts.get(jobId);
  if (!tr || !tr.segments || tr.segments.length === 0) {
    try {
      const res = await fetch(`/api/transcriptions/${jobId}`);
      if (!res.ok) return;
      tr = await res.json();
      state.transcripts.set(jobId, tr);
    } catch {
      showToast("Could not load transcript details.", "error");
      return;
    }
  }
  state.activeTranscriptId = jobId;
  el.viewerTitle.textContent = tr.title;
  el.viewerMeta.replaceChildren();

  const pills = [];
  if (tr.language_detected) {
    const prob = tr.language_probability ? ` ${Math.round(tr.language_probability * 100)}%` : "";
    pills.push(`${tr.language_detected.toUpperCase()}${prob}`);
  }
  pills.push(`${tr.word_count.toLocaleString()} words`);
  pills.push(`${tr.segment_count} segments`);
  if (tr.duration_seconds && tr.processing_seconds) {
    pills.push(`${(tr.duration_seconds / tr.processing_seconds).toFixed(1)}× realtime`);
  }
  pills.push(`${tr.model_name} · ${tr.compute_type} · ${tr.device.toUpperCase()}`);
  pills.forEach((txt) => {
    const b = document.createElement("span");
    b.className = "badge badge-neutral";
    b.textContent = txt;
    el.viewerMeta.appendChild(b);
  });

  if (tr.export_urls) {
    el.viewerDlTxt.href = tr.export_urls.txt || "#";
    el.viewerDlSrt.href = tr.export_urls.srt || "#";
    el.viewerDlVtt.href = tr.export_urls.vtt || "#";
    el.viewerDlJson.href = tr.export_urls.json || "#";
  }

  if (tr.audio_url) {
    el.viewerAudio.src = tr.audio_url;
    el.viewerAudioBar.hidden = false;
  } else {
    el.viewerAudio.removeAttribute("src");
    el.viewerAudioBar.hidden = true;
  }

  el.viewerSearch.value = "";
  renderViewerContent();
  el.transcriptViewer.hidden = false;
  el.transcriptViewer.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function closeTranscriptViewer() {
  state.activeTranscriptId = null;
  el.viewerAudio.pause();
  el.viewerAudio.removeAttribute("src");
  el.viewerAudio.load();
  el.transcriptViewer.hidden = true;
}

async function copyActiveTranscript(withTimestamps) {
  const tr = state.transcripts.get(state.activeTranscriptId);
  if (!tr) return;
  const text = withTimestamps
    ? (tr.segments || []).map((s) => `[${formatClock(s.start)}] ${s.text}`).join("\n")
    : tr.full_text || "";
  try {
    await navigator.clipboard.writeText(text);
    showToast(withTimestamps ? "Copied timestamped transcript." : "Copied transcript text.", "success");
  } catch {
    showToast("Could not access clipboard.", "error");
  }
}

async function handleCancelTranscript(jobId) {
  try {
    const res = await fetch(`/api/transcriptions/${jobId}/cancel`, { method: "POST" });
    if (res.ok) {
      const tr = await res.json();
      stopWatchingTranscript(jobId);
      upsertTranscript(tr);
      showToast("Transcription cancelled.");
    }
  } catch {
    showToast("Failed to cancel transcription.", "error");
  }
}

async function handleDeleteTranscript(jobId) {
  try {
    const res = await fetch(`/api/transcriptions/${jobId}`, { method: "DELETE" });
    if (res.ok || res.status === 404) {
      stopWatchingTranscript(jobId);
      state.transcripts.delete(jobId);
      state.lastTranscriptSpecs.delete(jobId);
      if (state.activeTranscriptId === jobId) closeTranscriptViewer();
      renderTranscriptList();
    }
  } catch {
    showToast("Failed to remove transcript.", "error");
  }
}

async function handleRetryTranscript(jobId) {
  const payload = state.lastTranscriptSpecs.get(jobId);
  if (!payload) return;
  try {
    const res = await fetch("/api/transcriptions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      showToast(await extractErrorMessage(res), "error");
      return;
    }
    const tr = await res.json();
    state.lastTranscriptSpecs.set(tr.id, payload);
    upsertTranscript(tr);
    watchTranscript(tr.id);
    showToast("Retrying transcription…");
  } catch {
    showToast("Network error while retrying.", "error");
  }
}

async function handleClearTranscripts() {
  const finished = Array.from(state.transcripts.values())
    .filter((t) => TERMINAL_STATUSES.has(t.status))
    .map((t) => t.id);
  await Promise.all(finished.map((id) => handleDeleteTranscript(id)));
}

async function loadExistingTranscripts() {
  try {
    const res = await fetch("/api/transcriptions");
    if (!res.ok) return;
    const list = await res.json();
    list.forEach((tr) => {
      state.transcripts.set(tr.id, tr);
      if (!TERMINAL_STATUSES.has(tr.status)) {
        watchTranscript(tr.id);
      }
    });
    renderTranscriptList();
  } catch {
    // ignore
  }
}
