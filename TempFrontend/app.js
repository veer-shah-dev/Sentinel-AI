const DETECTIONS = [
  "weapon",
  "person_detected",
  "crowd_detected",
  "no_person_present",
  "restricted_area_entry",
  "restricted_area_loitering",
  "unusual_eye_contact",
  "camera_covering",
];

const SEVERITY_CLASS = {
  high: "high",
  medium: "medium",
  low: "low",
};

const tabButtons = document.querySelectorAll(".tab-btn");
const tabPanels = document.querySelectorAll(".tab-panel");
const clockBadge = document.getElementById("clockBadge");

function toTitle(text) {
  return String(text || "event")
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

function formatTime(seconds) {
  const sec = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(sec / 60);
  const rem = sec - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
}

function showJson(node, obj) {
  node.textContent = JSON.stringify(obj, null, 2);
}

async function parseApiResponse(res) {
  const text = await res.text();
  if (!text) {
    return { ok: res.ok, status: res.status, data: {} };
  }

  try {
    return { ok: res.ok, status: res.status, data: JSON.parse(text) };
  } catch (_) {
    return {
      ok: res.ok,
      status: res.status,
      data: {
        error: `Non-JSON response (HTTP ${res.status})`,
        raw: text.slice(0, 500),
      },
    };
  }
}

function parseJsonText(value, fallback) {
  const raw = String(value || "").trim();
  if (!raw) {
    return fallback;
  }

  try {
    return JSON.parse(raw);
  } catch (_) {
    return fallback;
  }
}

function setClock() {
  const now = new Date();
  clockBadge.textContent = now.toLocaleTimeString();
}

setClock();
setInterval(setClock, 1000);

function switchTab(targetId) {
  tabButtons.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tabTarget === targetId);
  });

  tabPanels.forEach((panel) => {
    panel.classList.toggle("active", panel.id === targetId);
  });
}

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tabTarget));
});

function buildDetectionChecks(containerId, groupName, defaultSelected = []) {
  const container = document.getElementById(containerId);
  container.innerHTML = "";

  DETECTIONS.forEach((name) => {
    const id = `${groupName}_${name}`;
    const wrapper = document.createElement("label");
    wrapper.className = "check";

    const input = document.createElement("input");
    input.type = "checkbox";
    input.name = `${groupName}_detection`;
    input.value = name;
    input.id = id;
    input.checked = defaultSelected.includes(name);

    const labelText = document.createElement("span");
    labelText.textContent = toTitle(name);

    wrapper.appendChild(input);
    wrapper.appendChild(labelText);
    container.appendChild(wrapper);
  });
}

buildDetectionChecks("videoDetections", "video", ["weapon"]);
buildDetectionChecks("liveDetections", "live", ["weapon", "restricted_area_entry", "camera_covering"]);

document.querySelectorAll("[data-detection-group]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const group = btn.dataset.detectionGroup;
    const action = btn.dataset.action;
    const checks = [...document.querySelectorAll(`input[name='${group}_detection']`)];
    const checked = action === "all";
    checks.forEach((check) => {
      check.checked = checked;
    });
  });
});

const livePresetSecurity = document.getElementById("livePresetSecurity");
livePresetSecurity.addEventListener("click", () => {
  const targets = new Set([
    "weapon",
    "restricted_area_entry",
    "restricted_area_loitering",
    "camera_covering",
    "crowd_detected",
  ]);

  [...document.querySelectorAll("input[name='live_detection']")].forEach((check) => {
    check.checked = targets.has(check.value);
  });
});

function getSelected(group) {
  return [...document.querySelectorAll(`input[name='${group}_detection']:checked`)].map((node) => node.value);
}

function createEventCard(event, options = {}) {
  const { includeJump = false, onJump } = options;
  const threat = String(event.threat || "low");

  const card = document.createElement("article");
  card.className = `event-item ${SEVERITY_CLASS[threat] || ""}`;

  const title = document.createElement("h3");
  title.className = "event-title";
  title.textContent = toTitle(event.event_type || event.type || event.label || "event");

  const meta = document.createElement("div");
  meta.className = "event-meta";

  const confidence = Number(event.confidence);
  const confidenceText = Number.isFinite(confidence) ? `${(confidence * 100).toFixed(1)}%` : "N/A";
  const ts = Number(event.stream_elapsed_sec ?? event.timestamp_sec ?? 0);
  meta.innerHTML = `<span>${formatTime(ts)}</span><span>${threat.toUpperCase()} | ${confidenceText}</span>`;

  const desc = document.createElement("p");
  desc.className = "hint";
  desc.textContent = event.description || "";

  const image = document.createElement("img");
  image.className = "event-shot";
  image.alt = "event screenshot";

  if (event.screenshot?.url) {
    image.src = event.screenshot.url;
  } else if (event.screenshot) {
    image.src = event.screenshot;
  }

  card.appendChild(title);
  card.appendChild(meta);
  card.appendChild(desc);
  card.appendChild(image);

  if (includeJump) {
    const jumpBtn = document.createElement("button");
    jumpBtn.type = "button";
    jumpBtn.className = "jump-btn";
    jumpBtn.textContent = "Jump to Event";
    jumpBtn.addEventListener("click", () => onJump?.(event));
    card.appendChild(jumpBtn);
  }

  return card;
}

// ---------------- VIDEO ANALYSIS TAB ----------------

const form = document.getElementById("analysisForm");
const statusText = document.getElementById("statusText");
const output = document.getElementById("jsonOutput");
const submitBtn = document.getElementById("submitBtn");
const videoInput = document.getElementById("videoInput");
const videoResetBtn = document.getElementById("videoResetBtn");
const videoPlayer = document.getElementById("videoPlayer");
const bboxOverlay = document.getElementById("bboxOverlay");
const bboxToggle = document.getElementById("bboxToggle");
const timelineMarkers = document.getElementById("timelineMarkers");
const timelineHint = document.getElementById("timelineHint");
const eventList = document.getElementById("eventList");

const overlayCtx = bboxOverlay.getContext("2d");
let currentVideoUrl = null;
let analysisResult = null;
let normalizedEvents = [];
let overlayRaf = null;
let renderToken = 0;

function setStatus(text) {
  statusText.textContent = text;
}

function clearOverlay() {
  const width = bboxOverlay.clientWidth || 0;
  const height = bboxOverlay.clientHeight || 0;
  overlayCtx.clearRect(0, 0, width, height);
}

function resetPlayerState() {
  analysisResult = null;
  normalizedEvents = [];
  timelineMarkers.innerHTML = "";
  timelineHint.textContent = "No events yet";
  eventList.innerHTML = '<p class="empty-state">Run analysis to view event details.</p>';
  clearOverlay();
}

function loadSelectedVideo(file) {
  if (currentVideoUrl) {
    URL.revokeObjectURL(currentVideoUrl);
  }

  if (!file) {
    currentVideoUrl = null;
    videoPlayer.removeAttribute("src");
    videoPlayer.load();
    resetPlayerState();
    return;
  }

  currentVideoUrl = URL.createObjectURL(file);
  videoPlayer.src = currentVideoUrl;
  videoPlayer.load();
  resetPlayerState();
}

function normalizeEvents(result) {
  const events = Array.isArray(result?.events) ? result.events : [];
  return events
    .map((item, index) => ({
      id: `${item.type || "event"}-${index}`,
      event_type: item.type || item.label || "event",
      type: item.type || "event",
      threat: item.type === "weapon" || item.type === "camera_covering" ? "high" : "medium",
      description: item.label || toTitle(item.type || "event"),
      confidence: Number(item.confidence),
      timestamp_sec: Number(item.timestamp_sec) || 0,
      bounding_box: Array.isArray(item.bounding_box) ? item.bounding_box : null,
      frame_index: item.frame_index,
      screenshot: null,
    }))
    .sort((a, b) => a.timestamp_sec - b.timestamp_sec);
}

function renderTimeline() {
  timelineMarkers.innerHTML = "";
  const duration = Number(videoPlayer.duration) || Number(analysisResult?.video?.duration_sec) || 0;

  if (!normalizedEvents.length || duration <= 0) {
    timelineHint.textContent = "No events to mark";
    return;
  }

  timelineHint.textContent = `${normalizedEvents.length} event(s)`;

  normalizedEvents.forEach((evt) => {
    const marker = document.createElement("button");
    marker.className = "timeline-marker";
    marker.type = "button";
    const pct = Math.max(0, Math.min(100, (evt.timestamp_sec / duration) * 100));
    marker.style.left = `${pct}%`;
    marker.title = `${toTitle(evt.event_type)} at ${formatTime(evt.timestamp_sec)}`;
    marker.addEventListener("click", () => jumpToEvent(evt));
    timelineMarkers.appendChild(marker);
  });
}

function renderEventList() {
  if (!normalizedEvents.length) {
    eventList.innerHTML = '<p class="empty-state">No events detected in this video.</p>';
    return;
  }

  eventList.innerHTML = "";
  normalizedEvents.forEach((evt) => {
    const card = createEventCard(evt, {
      includeJump: true,
      onJump: jumpToEvent,
    });

    card.dataset.eventId = evt.id;
    eventList.appendChild(card);
  });
}

function jumpToEvent(evt) {
  videoPlayer.currentTime = Math.max(0, Number(evt.timestamp_sec) || 0);
  videoPlayer.play().catch(() => {});
}

function syncCanvasSize() {
  const rect = videoPlayer.getBoundingClientRect();
  if (!rect.width || !rect.height) {
    return;
  }

  const dpr = window.devicePixelRatio || 1;
  bboxOverlay.width = Math.floor(rect.width * dpr);
  bboxOverlay.height = Math.floor(rect.height * dpr);
  overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function getActiveEventsAt(timeSec) {
  if (!analysisResult) {
    return [];
  }

  const sampleFps = Number(analysisResult?.video?.sample_fps) || 2;
  const tolerance = Math.max(0.2, 0.5 / sampleFps);
  return normalizedEvents.filter((evt) => Math.abs(evt.timestamp_sec - timeSec) <= tolerance);
}

function drawOverlay() {
  syncCanvasSize();
  clearOverlay();

  if (!bboxToggle.checked || !analysisResult) {
    return;
  }

  const active = getActiveEventsAt(videoPlayer.currentTime).slice(0, 4);
  if (!active.length) {
    return;
  }

  const srcW = Number(analysisResult?.video?.width) || videoPlayer.videoWidth || 1;
  const srcH = Number(analysisResult?.video?.height) || videoPlayer.videoHeight || 1;
  const destW = bboxOverlay.clientWidth;
  const destH = bboxOverlay.clientHeight;
  const sx = destW / srcW;
  const sy = destH / srcH;

  overlayCtx.lineWidth = 2;
  overlayCtx.font = "12px Trebuchet MS, sans-serif";
  overlayCtx.textBaseline = "top";

  active.forEach((evt) => {
    if (!Array.isArray(evt.bounding_box) || evt.bounding_box.length !== 4) {
      return;
    }

    const [x1, y1, x2, y2] = evt.bounding_box.map((v) => Number(v) || 0);
    const x = x1 * sx;
    const y = y1 * sy;
    const w = Math.max((x2 - x1) * sx, 2);
    const h = Math.max((y2 - y1) * sy, 2);
    const label = `${toTitle(evt.event_type)} ${Number.isFinite(evt.confidence) ? `${(evt.confidence * 100).toFixed(1)}%` : ""}`.trim();

    overlayCtx.strokeStyle = "#ef4444";
    overlayCtx.fillStyle = "rgba(239, 68, 68, 0.15)";
    overlayCtx.fillRect(x, y, w, h);
    overlayCtx.strokeRect(x, y, w, h);

    const textWidth = overlayCtx.measureText(label).width + 8;
    overlayCtx.fillStyle = "#ef4444";
    overlayCtx.fillRect(x, Math.max(y - 18, 0), textWidth, 16);
    overlayCtx.fillStyle = "#ffffff";
    overlayCtx.fillText(label, x + 4, Math.max(y - 16, 0));
  });
}

function startOverlayLoop() {
  if (overlayRaf) {
    cancelAnimationFrame(overlayRaf);
    overlayRaf = null;
  }

  const tick = () => {
    drawOverlay();
    if (!videoPlayer.paused && !videoPlayer.ended) {
      overlayRaf = requestAnimationFrame(tick);
    }
  };

  overlayRaf = requestAnimationFrame(tick);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function seekVideo(video, timeSec) {
  await new Promise((resolve, reject) => {
    const onSeeked = () => {
      cleanup();
      resolve();
    };

    const onError = () => {
      cleanup();
      reject(new Error("Seek failed"));
    };

    const cleanup = () => {
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onError);
    };

    video.addEventListener("seeked", onSeeked);
    video.addEventListener("error", onError);
    video.currentTime = Math.max(0, timeSec);
  });
}

async function generateEventScreenshots(token) {
  if (!currentVideoUrl || !normalizedEvents.length) {
    return;
  }

  const thumbVideo = document.createElement("video");
  thumbVideo.preload = "auto";
  thumbVideo.muted = true;
  thumbVideo.src = currentVideoUrl;

  await new Promise((resolve, reject) => {
    thumbVideo.addEventListener("loadedmetadata", resolve, { once: true });
    thumbVideo.addEventListener("error", () => reject(new Error("Preview load failed")), { once: true });
  });

  const canvas = document.createElement("canvas");
  canvas.width = thumbVideo.videoWidth || 640;
  canvas.height = thumbVideo.videoHeight || 360;
  const ctx = canvas.getContext("2d");

  for (let i = 0; i < normalizedEvents.length; i += 1) {
    if (token !== renderToken) {
      return;
    }

    const evt = normalizedEvents[i];
    try {
      await seekVideo(thumbVideo, evt.timestamp_sec);
      ctx.drawImage(thumbVideo, 0, 0, canvas.width, canvas.height);
      evt.screenshot = canvas.toDataURL("image/jpeg", 0.82);
      const cardImage = eventList.querySelector(`[data-event-id='${evt.id}'] .event-shot`);
      if (cardImage) {
        cardImage.src = evt.screenshot;
      }
    } catch (_) {
      continue;
    }
  }
}

function setAnalysisResult(result) {
  analysisResult = result;
  normalizedEvents = normalizeEvents(result);
  renderTimeline();
  renderEventList();
  drawOverlay();

  renderToken += 1;
  const token = renderToken;
  generateEventScreenshots(token).catch(() => {});
}

async function pollJob(statusUrl) {
  for (let i = 0; i < 240; i += 1) {
    const res = await fetch(statusUrl);
    const parsed = await parseApiResponse(res);
    const data = parsed.data;
    showJson(output, data);

    if (data.status === "completed") {
      setStatus("Completed");
      return data;
    }

    if (data.status === "failed") {
      setStatus(`Failed: ${data.error || "unknown error"}`);
      return data;
    }

    setStatus(`Processing (${data.status})...`);
    await sleep(2000);
  }

  setStatus("Timed out waiting for result");
  return null;
}

videoInput.addEventListener("change", () => {
  loadSelectedVideo(videoInput.files[0]);
});

videoResetBtn.addEventListener("click", () => {
  form.reset();
  loadSelectedVideo(null);
  setStatus("Idle");
  showJson(output, {});
});

bboxToggle.addEventListener("change", drawOverlay);
videoPlayer.addEventListener("loadedmetadata", () => {
  renderTimeline();
  drawOverlay();
});
videoPlayer.addEventListener("timeupdate", drawOverlay);
videoPlayer.addEventListener("seeked", drawOverlay);
videoPlayer.addEventListener("play", startOverlayLoop);
videoPlayer.addEventListener("pause", () => {
  if (overlayRaf) {
    cancelAnimationFrame(overlayRaf);
    overlayRaf = null;
  }
  drawOverlay();
});
videoPlayer.addEventListener("ended", () => {
  if (overlayRaf) {
    cancelAnimationFrame(overlayRaf);
    overlayRaf = null;
  }
  drawOverlay();
});
window.addEventListener("resize", drawOverlay);

form.addEventListener("submit", async (submitEvent) => {
  submitEvent.preventDefault();

  const selectedFile = videoInput.files[0];
  if (selectedFile && !currentVideoUrl) {
    loadSelectedVideo(selectedFile);
  }

  resetPlayerState();
  renderToken += 1;

  const detections = getSelected("video");
  if (!videoInput.files.length) {
    setStatus("Please select a video file.");
    return;
  }

  if (!detections.length) {
    setStatus("Select at least one detection.");
    return;
  }

  submitBtn.disabled = true;
  setStatus("Uploading and creating job...");

  try {
    const formData = new FormData();
    formData.append("video", videoInput.files[0]);
    formData.append("detections", JSON.stringify(detections));
    formData.append("frame_sample_fps", document.getElementById("sampleFps").value || "2.0");
    formData.append("crowd_min_people", document.getElementById("crowdMinPeople").value || "3");
    formData.append("crowd_duration_sec", document.getElementById("crowdDurationSec").value || "2.0");
    formData.append("no_person_duration_sec", document.getElementById("noPersonDurationSec").value || "5.0");
    formData.append("restricted_area_loiter_duration_sec", document.getElementById("restrictedLoiterDurationSec").value || "3.0");

    const restrictedAreas = parseJsonText(document.getElementById("videoRestrictedAreas").value, []);
    if (Array.isArray(restrictedAreas) && restrictedAreas.length) {
      formData.append("restricted_areas", JSON.stringify(restrictedAreas));
    }

    const callbackUrl = document.getElementById("videoCallbackUrl").value.trim();
    if (callbackUrl) {
      formData.append("callback_url", callbackUrl);
    }

    const createRes = await fetch("/api/v1/analysis/jobs", {
      method: "POST",
      body: formData,
    });

    const parsedCreate = await parseApiResponse(createRes);
    const createData = parsedCreate.data;
    showJson(output, createData);

    if (!parsedCreate.ok) {
      setStatus(`Job creation failed: ${createData.error || "unknown error"}`);
      return;
    }

    const statusUrl = createData.status_url;
    if (!statusUrl) {
      setStatus("Job created, but status URL missing.");
      return;
    }

    setStatus("Job created, waiting for analysis result...");
    const finalData = await pollJob(statusUrl);

    if (finalData?.status === "completed" && finalData?.result) {
      setAnalysisResult(finalData.result);
    }
  } catch (err) {
    setStatus("Request failed");
    showJson(output, { error: String(err) });
  } finally {
    submitBtn.disabled = false;
  }
});

// ---------------- LIVE CCTV TAB ----------------

const liveForm = document.getElementById("liveForm");
const liveStartBtn = document.getElementById("liveStartBtn");
const liveStopBtn = document.getElementById("liveStopBtn");
const liveSourceUrl = document.getElementById("liveSourceUrl");
const liveJsonOutput = document.getElementById("liveJsonOutput");
const liveStatusText = document.getElementById("liveStatusText");
const liveStreamIdNode = document.getElementById("liveStreamId");
const liveSessionStatus = document.getElementById("liveSessionStatus");
const liveFrames = document.getElementById("liveFrames");
const liveEventsCount = document.getElementById("liveEventsCount");
const liveEventList = document.getElementById("liveEventList");
const livePreviewImage = document.getElementById("livePreviewImage");
const livePreviewMeta = document.getElementById("livePreviewMeta");
const liveAutoScroll = document.getElementById("liveAutoScroll");
const liveSoundAlert = document.getElementById("liveSoundAlert");

let liveStreamId = null;
let liveEventSource = null;
let liveStatusTimer = null;
let liveLastSeq = 0;

function setLiveStatus(text) {
  liveStatusText.textContent = text;
}

function playAlertTone() {
  if (!liveSoundAlert.checked) {
    return;
  }

  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = "sine";
    osc.frequency.value = 760;
    gain.gain.value = 0.04;

    osc.connect(gain);
    gain.connect(ctx.destination);

    osc.start();
    osc.stop(ctx.currentTime + 0.14);
    setTimeout(() => ctx.close(), 400);
  } catch (_) {
    // ignore audio errors
  }
}

function resetLiveUi() {
  liveStreamId = null;
  liveLastSeq = 0;
  liveStreamIdNode.textContent = "-";
  liveSessionStatus.textContent = "-";
  liveFrames.textContent = "0";
  liveEventsCount.textContent = "0";
  livePreviewImage.removeAttribute("src");
  livePreviewMeta.textContent = "No event yet";
  liveEventList.innerHTML = '<p class="empty-state">Start a live session to receive events.</p>';
}

function appendLiveEvent(event) {
  if (liveEventList.querySelector(".empty-state")) {
    liveEventList.innerHTML = "";
  }

  const card = createEventCard(event);
  liveEventList.prepend(card);

  const maxCards = 80;
  while (liveEventList.children.length > maxCards) {
    liveEventList.removeChild(liveEventList.lastChild);
  }

  if (event.screenshot?.url) {
    livePreviewImage.src = event.screenshot.url;
  }

  const threat = String(event.threat || "low").toUpperCase();
  const conf = Number(event.confidence);
  livePreviewMeta.textContent = `${toTitle(event.event_type)} | ${threat} | ${Number.isFinite(conf) ? `${(conf * 100).toFixed(1)}%` : "N/A"}`;

  liveLastSeq = Math.max(liveLastSeq, Number(event.seq) || 0);
  liveEventsCount.textContent = String(Number(liveEventsCount.textContent || 0) + 1);

  if (liveAutoScroll.checked) {
    liveEventList.scrollTop = 0;
  }

  playAlertTone();
}

function closeLiveEventSource() {
  if (liveEventSource) {
    liveEventSource.close();
    liveEventSource = null;
  }
}

async function fetchLiveStatus() {
  if (!liveStreamId) {
    return;
  }

  try {
    const res = await fetch(`/api/v1/live-streams/${liveStreamId}`);
    const parsed = await parseApiResponse(res);
    const data = parsed.data;
    showJson(liveJsonOutput, data);

    if (!parsed.ok) {
      setLiveStatus(`Status fetch failed: ${data.error || "unknown"}`);
      return;
    }

    liveSessionStatus.textContent = data.status || "-";
    liveFrames.textContent = String(data.processed_frames || 0);

    if (data.events_count !== undefined && data.events_count !== null) {
      liveEventsCount.textContent = String(data.events_count);
    }

    if (data.status === "failed") {
      setLiveStatus(`Failed: ${data.error || "unknown"}`);
      closeLiveEventSource();
      liveStartBtn.disabled = false;
      liveStopBtn.disabled = true;
      liveStreamId = null;
      if (liveStatusTimer) {
        clearInterval(liveStatusTimer);
        liveStatusTimer = null;
      }
    }

    if (data.status === "stopped") {
      setLiveStatus("Stopped");
      closeLiveEventSource();
      liveStartBtn.disabled = false;
      liveStopBtn.disabled = true;
      liveStreamId = null;
      if (liveStatusTimer) {
        clearInterval(liveStatusTimer);
        liveStatusTimer = null;
      }
    }
  } catch (err) {
    setLiveStatus(`Status fetch error: ${String(err)}`);
  }
}

async function backfillLiveEvents() {
  if (!liveStreamId) {
    return;
  }

  try {
    const res = await fetch(`/api/v1/live-streams/${liveStreamId}/events?after_seq=${liveLastSeq}&limit=100`);
    const parsed = await parseApiResponse(res);
    const data = parsed.data;

    if (!parsed.ok) {
      return;
    }

    const events = Array.isArray(data.events) ? data.events : [];
    events.forEach((event) => appendLiveEvent(event));
  } catch (_) {
    // ignore backfill errors
  }
}

function connectLiveEventStream() {
  closeLiveEventSource();

  if (!liveStreamId) {
    return;
  }

  const streamUrl = `/api/v1/live-streams/${liveStreamId}/events/stream`;
  liveEventSource = new EventSource(streamUrl);

  liveEventSource.onopen = () => {
    setLiveStatus("Monitoring live stream...");
  };

  liveEventSource.onmessage = (message) => {
    try {
      const event = JSON.parse(message.data);
      appendLiveEvent(event);
    } catch (_) {
      // ignore malformed payloads
    }
  };

  liveEventSource.onerror = async () => {
    setLiveStatus("Realtime channel interrupted. Reconnecting...");
    closeLiveEventSource();
    await backfillLiveEvents();

    if (liveStreamId) {
      setTimeout(() => {
        if (liveStreamId) {
          connectLiveEventStream();
        }
      }, 2000);
    }
  };
}

liveForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (liveStreamId) {
    setLiveStatus("A live session is already running. Stop it before starting another.");
    return;
  }

  const detections = getSelected("live");
  if (!liveSourceUrl.value.trim()) {
    setLiveStatus("Please enter a stream URL.");
    return;
  }

  if (!detections.length) {
    setLiveStatus("Select at least one detection.");
    return;
  }

  liveStartBtn.disabled = true;
  liveStopBtn.disabled = true;
  setLiveStatus("Starting live stream session...");

  try {
    const payload = {
      source_url: liveSourceUrl.value.trim(),
      detections,
      frame_sample_fps: Number(document.getElementById("liveSampleFps").value || 2.0),
      event_cooldown_sec: Number(document.getElementById("liveEventCooldown").value || 1.5),
      crowd_min_people: Number(document.getElementById("liveCrowdMinPeople").value || 3),
      crowd_duration_sec: Number(document.getElementById("liveCrowdDurationSec").value || 2.0),
      no_person_duration_sec: Number(document.getElementById("liveNoPersonDurationSec").value || 5.0),
      restricted_area_loiter_duration_sec: Number(document.getElementById("liveRestrictedLoiterDurationSec").value || 3.0),
    };

    const restrictedAreas = parseJsonText(document.getElementById("liveRestrictedAreas").value, []);
    if (Array.isArray(restrictedAreas) && restrictedAreas.length) {
      payload.restricted_areas = restrictedAreas;
    }

    const callbackUrl = document.getElementById("liveCallbackUrl").value.trim();
    if (callbackUrl) {
      payload.callback_url = callbackUrl;
    }

    const callbackSecret = document.getElementById("liveCallbackSecret").value.trim();
    if (callbackSecret) {
      payload.callback_secret = callbackSecret;
    }

    const callbackHeaders = parseJsonText(document.getElementById("liveCallbackHeaders").value, {});
    if (callbackHeaders && typeof callbackHeaders === "object" && Object.keys(callbackHeaders).length > 0) {
      payload.callback_headers = callbackHeaders;
    }

    const res = await fetch("/api/v1/live-streams", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    const parsed = await parseApiResponse(res);
    const data = parsed.data;
    showJson(liveJsonOutput, data);

    if (!parsed.ok) {
      setLiveStatus(`Failed to start: ${data.error || "unknown error"}`);
      liveStartBtn.disabled = false;
      return;
    }

    resetLiveUi();
    liveStreamId = data.stream_id;
    liveStreamIdNode.textContent = liveStreamId;
    liveSessionStatus.textContent = data.status || "starting";
    setLiveStatus("Session created. Connecting realtime channel...");

    connectLiveEventStream();
    await fetchLiveStatus();

    if (liveStatusTimer) {
      clearInterval(liveStatusTimer);
    }
    liveStatusTimer = setInterval(fetchLiveStatus, 3000);

    liveStartBtn.disabled = true;
    liveStopBtn.disabled = false;
  } catch (err) {
    setLiveStatus(`Start request failed: ${String(err)}`);
    liveStartBtn.disabled = false;
  } finally {
    if (!liveStreamId) {
      liveStartBtn.disabled = false;
    }
  }
});

liveStopBtn.addEventListener("click", async () => {
  if (!liveStreamId) {
    return;
  }

  liveStopBtn.disabled = true;
  setLiveStatus("Stopping session...");

  try {
    const res = await fetch(`/api/v1/live-streams/${liveStreamId}/stop`, {
      method: "POST",
    });
    const parsed = await parseApiResponse(res);
    const data = parsed.data;
    showJson(liveJsonOutput, data);

    if (!parsed.ok) {
      setLiveStatus(`Stop failed: ${data.error || "unknown error"}`);
      liveStopBtn.disabled = false;
      return;
    }

    setLiveStatus("Stop requested.");
    await sleep(400);
    await fetchLiveStatus();
  } catch (err) {
    setLiveStatus(`Stop error: ${String(err)}`);
    liveStopBtn.disabled = false;
  }
});

window.addEventListener("beforeunload", () => {
  closeLiveEventSource();
  if (liveStatusTimer) {
    clearInterval(liveStatusTimer);
  }
});
