/* SilentSpeech UI — video only; never requests microphone */

const API = "";
const DONE_KEY = "silentspeech.record.done.v1";
const PASSAGE_DONE_KEY = "silentspeech.passage.done.v1";
const FRAME_MS = 40;
const CHUNK_FRAMES = 6;
const ROI_FRESH_MS = 280;

let stream = null;
let liveTimer = null;
let liveBusy = false;
let sessionId = "web-" + Math.random().toString(36).slice(2);
let visemeData = null;
let recordPrompts = [];
let recordIndex = 0;
let recordDone = new Set();
let recordBusy = false;
let recordPreviewTimer = null;
let recordPreviewInFlight = false;
let calVisemeDone = new Set();
let calTimer = null;
let captureCanvas = null;
let mouthRaf = 0;
let lastRoiBitmap = null;
let lastRoiAt = 0;
let lastRoi = null;
let lastFaceOk = false;
let lastFaceKind = "";
let recordMode = "passage";
let recordPassage = null;
let passageAbort = false;
let passageRunning = false;
let calCameraEnabled = false;
let recordCameraEnabled = false;
let liveCameraActive = false;

function captureDurationSec(text) {
  const words = (text || "").trim().split(/\s+/).filter(Boolean).length || 1;
  const raw = 1.2 + 0.45 * words;
  return Math.min(6, Math.max(3, raw));
}

function captureCanvasEl() {
  if (!captureCanvas) captureCanvas = document.createElement("canvas");
  return captureCanvas;
}

async function getCamera(videoEl) {
  if (!stream) {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
  }
  if (videoEl && videoEl.srcObject !== stream) {
    videoEl.srcObject = stream;
    await videoEl.play();
  }
  refreshCameraUi();
  return stream;
}

function stopCameraTracks() {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  for (const id of ["cam-cal", "cam-rec", "cam-live"]) {
    const v = document.getElementById(id);
    if (v) v.srcObject = null;
  }
}

function releaseCameraIfIdle() {
  if (liveTimer) return;
  if (liveCameraActive) return;
  if (calCameraEnabled || recordCameraEnabled) return;
  stopCameraTracks();
  refreshCameraUi();
}

function setPanelCameraLive(key, on) {
  const wrap = document.querySelector(`[data-camera-wrap="${key}"]`);
  if (wrap) wrap.classList.toggle("camera-idle", !on);
}

function refreshCameraUi() {
  const anyOn = !!stream && (calCameraEnabled || recordCameraEnabled || liveCameraActive);
  const global = document.getElementById("global-camera-state");
  if (global) {
    global.classList.toggle("off", !anyOn);
    global.classList.toggle("on", anyOn);
    global.textContent = anyOn ? "Camera: on" : "Camera: off";
  }
  const panels = [
    ["rec", recordCameraEnabled && !!stream, "Camera: off", "Camera: on"],
    ["cal", calCameraEnabled && !!stream, "Camera: off", "Camera: on"],
    [
      "live",
      liveCameraActive && !!stream,
      "Camera: off — press Start to turn on",
      "Camera: on — live",
    ],
  ];
  for (const [key, on, offText, onText] of panels) {
    const el = document.getElementById(`camera-state-${key}`);
    if (el) {
      el.classList.toggle("off", !on);
      el.classList.toggle("on", on);
      el.textContent = on ? onText : offText;
    }
    setPanelCameraLive(key, on);
  }
  const btnRec = document.getElementById("btn-enable-cam-rec");
  const btnCal = document.getElementById("btn-enable-cam-cal");
  if (btnRec) btnRec.hidden = recordCameraEnabled && !!stream;
  if (btnCal) btnCal.hidden = calCameraEnabled && !!stream;
}

function captureFrame(videoEl) {
  const w = videoEl.videoWidth;
  const h = videoEl.videoHeight;
  if (!w || !h) return null;
  const c = captureCanvasEl();
  if (c.width !== w || c.height !== h) {
    c.width = w;
    c.height = h;
  }
  c.getContext("2d").drawImage(videoEl, 0, 0);
  return c.toDataURL("image/jpeg", 0.72);
}

function activeMouthCanvas() {
  const cal = document.getElementById("panel-calibrate");
  if (cal && cal.classList.contains("active")) {
    return document.getElementById("cal-mouth-crop");
  }
  return document.getElementById("record-mouth-crop");
}

function activeMouthVideo() {
  const cal = document.getElementById("panel-calibrate");
  if (cal && cal.classList.contains("active")) {
    return document.getElementById("cam-cal");
  }
  const rec = document.getElementById("panel-record");
  if (rec && rec.classList.contains("active")) {
    return document.getElementById("cam-rec");
  }
  const live = document.getElementById("panel-live");
  if (live && live.classList.contains("active")) {
    return document.getElementById("cam-live");
  }
  return null;
}

function activeOverlay() {
  const cal = document.getElementById("panel-calibrate");
  if (cal && cal.classList.contains("active")) return document.getElementById("overlay-cal");
  const rec = document.getElementById("panel-record");
  if (rec && rec.classList.contains("active")) return document.getElementById("overlay-rec");
  const live = document.getElementById("panel-live");
  if (live && live.classList.contains("active")) return document.getElementById("overlay-live");
  return null;
}

function applyRoiFromFrame(data) {
  if (!data) return;
  if (data.roi && data.face_in_frame) {
    lastRoi = {
      x0: data.roi.x0,
      y0: data.roi.y0,
      x1: data.roi.x1,
      y1: data.roi.y1,
      frame_width: data.frame_width,
      frame_height: data.frame_height,
      mode: data.crop_mode || "lips",
      anchors: data.anchors || null,
    };
  } else if (data.face_in_frame === false) {
    lastRoi = null;
  }
  if (data.mouth_crop_b64) acceptRoiJpeg(data.mouth_crop_b64);
}

/** Keep in sync with silentspeech/vision/overlay.py::map_native_roi_to_display. */
function mapNativeRectToDisplay(
  x0,
  y0,
  x1,
  y1,
  frameW,
  frameH,
  videoW,
  videoH,
  displayW,
  displayH,
  objectFit,
  mirrorX
) {
  if (!(frameW > 0 && frameH > 0 && videoW > 0 && videoH > 0 && displayW > 0 && displayH > 0)) {
    return { x0: 0, y0: 0, x1: 0, y1: 0 };
  }
  const sx = videoW / frameW;
  const sy = videoH / frameH;
  x0 *= sx;
  x1 *= sx;
  y0 *= sy;
  y1 *= sy;
  const fit = (objectFit || "cover").trim().toLowerCase();
  let dx0;
  let dy0;
  let dx1;
  let dy1;
  if (fit === "fill") {
    dx0 = x0 * (displayW / videoW);
    dx1 = x1 * (displayW / videoW);
    dy0 = y0 * (displayH / videoH);
    dy1 = y1 * (displayH / videoH);
  } else {
    const scale =
      fit === "contain"
        ? Math.min(displayW / videoW, displayH / videoH)
        : Math.max(displayW / videoW, displayH / videoH);
    const ox = (displayW - videoW * scale) / 2;
    const oy = (displayH - videoH * scale) / 2;
    dx0 = x0 * scale + ox;
    dy0 = y0 * scale + oy;
    dx1 = x1 * scale + ox;
    dy1 = y1 * scale + oy;
  }
  if (mirrorX) {
    const mx0 = displayW - dx1;
    const mx1 = displayW - dx0;
    dx0 = mx0;
    dx1 = mx1;
  }
  return { x0: dx0, y0: dy0, x1: dx1, y1: dy1 };
}

function drawLocalMouth(ctx, video, roi) {
  const w = video.videoWidth;
  const h = video.videoHeight;
  if (!w || !h || !roi) return false;
  const fw = roi.frame_width || w;
  const fh = roi.frame_height || h;
  const scaleX = w / fw;
  const scaleY = h / fh;
  const rw = Math.max(2, (roi.x1 - roi.x0) * scaleX);
  const rh = Math.max(2, (roi.y1 - roi.y0) * scaleY);
  const side = Math.max(rw, rh);
  let sx = roi.x0 * scaleX + rw / 2 - side / 2;
  let sy = roi.y0 * scaleY + rh / 2 - side / 2;
  sx = Math.max(0, Math.min(Math.max(0, w - side), sx));
  sy = Math.max(0, Math.min(Math.max(0, h - side), sy));
  ctx.filter = "grayscale(1)";
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(video, sx, sy, side, side, 0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.filter = "none";
  return true;
}

function drawMouthOverlay(overlay, video, roi) {
  if (!overlay || !video) return;
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const displayW = overlay.clientWidth || video.clientWidth;
  const displayH = overlay.clientHeight || video.clientHeight;
  if (!vw || !vh || !displayW || !displayH) return;
  const dpr = window.devicePixelRatio || 1;
  const bw = Math.max(1, Math.round(displayW * dpr));
  const bh = Math.max(1, Math.round(displayH * dpr));
  if (overlay.width !== bw || overlay.height !== bh) {
    overlay.width = bw;
    overlay.height = bh;
  }
  const ctx = overlay.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, displayW, displayH);
  if (!roi) return;
  const fw = roi.frame_width || vw;
  const fh = roi.frame_height || vh;
  const fit = (getComputedStyle(video).objectFit || "cover").trim();
  const box = mapNativeRectToDisplay(
    roi.x0,
    roi.y0,
    roi.x1,
    roi.y1,
    fw,
    fh,
    vw,
    vh,
    displayW,
    displayH,
    fit,
    true
  );
  const boxW = box.x1 - box.x0;
  const boxH = box.y1 - box.y0;
  ctx.strokeStyle = roi.mode === "face_lower_third" ? "#f5a623" : "#3dd68c";
  ctx.lineWidth = Math.max(2, displayW / 240);
  ctx.strokeRect(box.x0, box.y0, boxW, boxH);
  if (roi.anchors) {
    ctx.fillStyle = "rgba(245, 246, 248, 0.55)";
    const r = Math.max(2.5, displayW / 220);
    for (const key of ["left_eye", "right_eye", "nose"]) {
      const p = roi.anchors[key];
      if (!p || p.length < 2) continue;
      const mapped = mapNativeRectToDisplay(
        p[0],
        p[1],
        p[0],
        p[1],
        fw,
        fh,
        vw,
        vh,
        displayW,
        displayH,
        fit,
        true
      );
      ctx.beginPath();
      ctx.arc((mapped.x0 + mapped.x1) / 2, (mapped.y0 + mapped.y1) / 2, r, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function paintMouthLoop() {
  const canvas = activeMouthCanvas();
  const video = activeMouthVideo();
  if (canvas && video) {
    const ctx = canvas.getContext("2d");
    const drew = video.videoWidth && lastRoi && drawLocalMouth(ctx, video, lastRoi);
    if (!drew) {
      const now = performance.now();
      if (lastRoiBitmap && now - lastRoiAt < ROI_FRESH_MS) {
        ctx.filter = "none";
        ctx.drawImage(lastRoiBitmap, 0, 0, canvas.width, canvas.height);
      } else {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
    }
  }
  drawMouthOverlay(activeOverlay(), video, lastRoi);
  mouthRaf = requestAnimationFrame(paintMouthLoop);
}

function acceptRoiJpeg(b64) {
  if (!b64) return;
  const im = new Image();
  im.onload = () => {
    lastRoiBitmap = im;
    lastRoiAt = performance.now();
  };
  im.src = b64.indexOf("data:") === 0 ? b64 : `data:image/jpeg;base64,${b64}`;
}

function setFaceStatus(kind, text) {
  const el = document.getElementById("record-face-status");
  const label = document.getElementById("record-face-status-text");
  if (!el || !label) return;
  el.classList.remove("ok", "warn", "err");
  if (kind) el.classList.add(kind);
  label.textContent = text;
  lastFaceKind = kind || "";
  lastFaceOk = kind === "ok";
}

function faceStatusFromFrame(data) {
  if (!data) {
    setFaceStatus("warn", "Waiting for camera frame…");
    return;
  }
  if (data.http_error) {
    setFaceStatus("err", "Frame analysis failed — not a camera problem");
    return;
  }
  if (data.detector_ready === false) {
    setFaceStatus(
      "err",
      "Face detector not loaded — " + (data.detector_error || "MediaPipe model missing")
    );
    return;
  }
  if (
    data.face_in_frame &&
    (data.crop_mode === "lips" || data.crop_mode === "lower_face") &&
    data.mouth_ok
  ) {
    setFaceStatus("ok", "Mouth locked (face landmarks)");
    return;
  }
  if (data.face_in_frame && data.crop_mode === "face_lower_third") {
    setFaceStatus("ok", "Face found — using lower-face crop (lips not locked)");
    return;
  }
  if (data.face_in_frame && data.mouth_ok) {
    setFaceStatus("ok", "Mouth region found");
    return;
  }
  if (data.face_in_frame && !data.mouth_ok) {
    setFaceStatus("warn", "Face found, mouth crop failed — move closer / center your mouth");
    return;
  }
  setFaceStatus("warn", "No face detected — look at the camera");
}

function persistDone() {
  localStorage.setItem(DONE_KEY, JSON.stringify([...recordDone]));
}

function firstIncompleteIndex() {
  for (let i = 0; i < recordPrompts.length; i++) {
    if (!recordDone.has(recordPrompts[i].id)) return i;
  }
  return -1;
}

function currentPrompt() {
  return recordPrompts[recordIndex] || null;
}

function passageComplete() {
  try {
    return localStorage.getItem(PASSAGE_DONE_KEY) === (recordPassage && recordPassage.id);
  } catch (_) {
    return false;
  }
}

function markPassageComplete() {
  if (recordPassage) localStorage.setItem(PASSAGE_DONE_KEY, recordPassage.id);
}

function formatDuration(sec) {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function applyRecordMode() {
  const classicOn = document.getElementById("toggle-classic-cards").checked;
  recordMode = classicOn ? "classic" : "passage";
  document.getElementById("classic-ui").hidden = !classicOn;
  document.getElementById("passage-ui").hidden = classicOn;
  document.getElementById("btn-record-skip").hidden = !classicOn;
  const abortBtn = document.getElementById("btn-record-abort");
  abortBtn.hidden = !(passageRunning && !classicOn);
  const hint = document.getElementById("record-hint");
  const startBtn = document.getElementById("btn-record-start");
  if (classicOn) {
    hint.textContent =
      "Silently mouth the words on screen. Video only — this page never asks for a microphone. Space or Enter starts the countdown.";
    startBtn.textContent = "Start countdown (Space)";
  } else {
    hint.textContent =
      "One giant silent read. Wait for a green face light, then Space once. Text auto-advances. Space aborts. Video only — no microphone.";
    startBtn.textContent = "Start reading (Space)";
  }
  renderRecordPrompt();
}

function renderPassageIdle() {
  const currentEl = document.getElementById("passage-current");
  const upcomingEl = document.getElementById("passage-upcoming");
  const completeEl = document.getElementById("record-complete");
  const startBtn = document.getElementById("btn-record-start");
  const progress = document.getElementById("record-progress");
  if (!recordPassage) {
    currentEl.textContent = "Loading passage…";
    upcomingEl.textContent = "";
    return;
  }
  const done = passageComplete();
  completeEl.hidden = !done;
  startBtn.disabled = recordBusy || done;
  progress.textContent = done
    ? `${recordPassage.sentence_count} sentences · ${formatDuration(recordPassage.duration_sec)} · saved`
    : `${recordPassage.sentence_count} sentences · about ${formatDuration(recordPassage.duration_sec)} silent reading`;
  if (done) {
    currentEl.textContent = "";
    upcomingEl.textContent = "";
    return;
  }
  const first = recordPassage.sentences[0];
  currentEl.textContent = first ? first.text : "";
  upcomingEl.innerHTML = recordPassage.sentences
    .slice(1, 4)
    .map((s, i) => `<div class="${i === 0 ? "next-line" : ""}">${s.text}</div>`)
    .join("");
}

function renderClassicPrompt() {
  const total = recordPrompts.length;
  const captured = recordDone.size;
  const remaining = Math.max(0, total - captured);
  const progress = document.getElementById("record-progress");
  const promptEl = document.getElementById("record-prompt");
  const completeEl = document.getElementById("record-complete");
  const startBtn = document.getElementById("btn-record-start");
  const skipBtn = document.getElementById("btn-record-skip");
  progress.textContent = total
    ? `${captured} / ${total} captured · ${remaining} remaining`
    : "No prompts loaded";

  if (total && remaining === 0) {
    completeEl.hidden = false;
    promptEl.textContent = "";
    startBtn.disabled = true;
    skipBtn.disabled = true;
    return;
  }
  completeEl.hidden = true;
  startBtn.disabled = recordBusy;
  skipBtn.disabled = recordBusy;
  const p = currentPrompt();
  if (p && recordDone.has(p.id)) {
    const next = firstIncompleteIndex();
    if (next >= 0) recordIndex = next;
  }
  const shown = currentPrompt();
  promptEl.textContent = shown ? shown.text : "(no prompts)";
}

function renderRecordPrompt() {
  if (recordMode === "passage") renderPassageIdle();
  else renderClassicPrompt();
}

function setTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === name);
  });
  document.querySelectorAll(".panel").forEach((p) => {
    p.classList.toggle("active", p.id === `panel-${name}`);
  });
  refreshCameraUi();
}

document.querySelectorAll(".tabs button").forEach((btn) => {
  btn.addEventListener("click", () => setTab(btn.dataset.tab));
});

async function loadVisemes() {
  const r = await fetch(`${API}/api/visemes`);
  visemeData = await r.json();
  recordPrompts = visemeData.recording_prompts || (visemeData.recording_sentences || []).map((text, i) => ({
    id: `rec-${i}`,
    text,
    duration_sec: captureDurationSec(text),
  }));
  recordPassage = visemeData.recording_passage || null;
  const box = document.getElementById("viseme-prompts");
  box.innerHTML = "";
  (visemeData.prompts || []).forEach((p) => {
    const b = document.createElement("button");
    b.textContent = `Practice: ${p.text}`;
    b.type = "button";
    b.onclick = () => {
      calVisemeDone.add(p.id);
      document.getElementById("cal-status").textContent = `Done: ${p.text}`;
    };
    box.appendChild(b);
  });
}

async function restoreRecordProgress() {
  let serverIds = [];
  try {
    const r = await fetch(`${API}/api/recordings`);
    const data = await r.json();
    serverIds = (data.items || []).map((x) => x.prompt_id).filter(Boolean);
    const passageIds = new Set((recordPassage && recordPassage.sentences || []).map((s) => s.id));
    if (recordPassage && serverIds.some((id) => passageIds.has(id))) {
      markPassageComplete();
    }
  } catch (_) {
    /* offline / first load */
  }
  let localIds = [];
  try {
    localIds = JSON.parse(localStorage.getItem(DONE_KEY) || "[]");
    if (!Array.isArray(localIds)) localIds = [];
  } catch (_) {
    localIds = [];
  }
  recordDone = new Set([...serverIds, ...localIds]);
  persistDone();
  const next = firstIncompleteIndex();
  recordIndex = next >= 0 ? next : 0;
  applyRecordMode();
}

function updateCalChecklist(metrics) {
  const ul = document.getElementById("cal-checklist");
  const items = [
    ["Face in frame", metrics.face_in_frame],
    ["Lighting", metrics.lighting_score >= 0.5],
    ["Landmark stability", metrics.stability >= 0.6],
    ["Mouth visible", metrics.mouth_visible >= 0.5],
  ];
  ul.innerHTML = items
    .map(
      ([label, ok]) =>
        `<li class="${ok ? "pass" : "fail"}">${ok ? "✓" : "○"} ${label}</li>`
    )
    .join("");
  return items.every(([, ok]) => ok);
}

async function startCalLoop() {
  const video = document.getElementById("cam-cal");
  if (!calCameraEnabled || !stream) return;
  if (calTimer) return;
  calTimer = setInterval(async () => {
    if (!document.getElementById("panel-calibrate").classList.contains("active")) return;
    const b64 = captureFrame(video);
    if (!b64) return;
    const res = await fetch(`${API}/api/frame`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: b64, session_id: "calibrate" }),
    });
    if (!res.ok) return;
    const lastMetrics = await res.json();
    updateCalChecklist(lastMetrics);
    applyRoiFromFrame(lastMetrics);
  }, 200);
}

async function startRecordPreview() {
  const video = document.getElementById("cam-rec");
  if (!recordCameraEnabled || !stream) return;
  try {
    const health = await fetch(`${API}/health`).then((r) => r.json());
    if (health && health.face_landmarker === false) {
      setFaceStatus(
        "err",
        "Face detector not loaded — " +
          (health.face_landmarker_error || "MediaPipe model missing")
      );
    }
  } catch (_) {
    /* health is optional; frame loop reports detector errors */
  }
  if (recordPreviewTimer) return;
  recordPreviewTimer = setInterval(async () => {
    if (!document.getElementById("panel-record").classList.contains("active")) return;
    if (recordBusy) return;
    if (recordPreviewInFlight) return;
    recordPreviewInFlight = true;
    try {
      const b64 = captureFrame(video);
      if (!b64) {
        setFaceStatus("warn", "Waiting for camera frame…");
        return;
      }
      const res = await fetch(`${API}/api/frame`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_b64: b64, session_id: "record-preview" }),
      });
      if (!res.ok) {
        faceStatusFromFrame({ http_error: true, detector_ready: true });
        return;
      }
      const data = await res.json();
      faceStatusFromFrame(data);
      applyRoiFromFrame(data);
    } finally {
      recordPreviewInFlight = false;
    }
  }, 150);
}

async function enableCalCamera() {
  const video = document.getElementById("cam-cal");
  const status = document.getElementById("cal-status");
  try {
    await getCamera(video);
    calCameraEnabled = true;
    refreshCameraUi();
    if (status) status.textContent = "";
    await startCalLoop();
  } catch (_) {
    calCameraEnabled = false;
    refreshCameraUi();
    if (status) status.textContent = "Camera blocked — allow video (no mic).";
  }
}

async function enableRecordCamera() {
  const video = document.getElementById("cam-rec");
  try {
    await getCamera(video);
    recordCameraEnabled = true;
    refreshCameraUi();
    setFaceStatus("warn", "Waiting for camera frame…");
    document.getElementById("record-status").textContent = "";
    await startRecordPreview();
  } catch (_) {
    recordCameraEnabled = false;
    refreshCameraUi();
    setFaceStatus("err", "Camera off — allow video (no microphone)");
    document.getElementById("record-status").textContent =
      "Camera blocked — allow video (no microphone).";
  }
}

document.getElementById("btn-enable-cam-cal").onclick = () => {
  enableCalCamera();
};
document.getElementById("btn-enable-cam-rec").onclick = () => {
  enableRecordCamera();
};

document.getElementById("btn-save-cal").onclick = async () => {
  const video = document.getElementById("cam-cal");
    const b64 = captureFrame(video);
    if (!b64) {
      document.getElementById("cal-status").textContent = "Camera off — no frame yet.";
      return;
    }
    const res = await fetch(`${API}/api/frame`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: b64, session_id: "calibrate" }),
    });
  const m = await res.json();
  const body = {
    lighting: m.lighting_score,
    stability: m.stability,
    mouth_visible: m.mouth_visible,
    viseme_prompts: [...calVisemeDone],
    camera_id: "browser-default",
  };
  const save = await fetch(`${API}/api/calibration`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const out = await save.json();
  document.getElementById("cal-status").textContent = out.passed
    ? "Calibration saved — passed"
    : "Calibration saved — complete more checks";
};

document.getElementById("btn-live-start").onclick = async () => {
  const video = document.getElementById("cam-live");
  try {
    await getCamera(video);
  } catch (_) {
    liveCameraActive = false;
    refreshCameraUi();
    document.getElementById("live-text").textContent =
      "Camera blocked — allow video (no microphone).";
    return;
  }
  liveCameraActive = true;
  refreshCameraUi();
  await fetch(`${API}/api/session/${sessionId}/reset`, { method: "POST" });
  if (liveTimer) clearInterval(liveTimer);
  liveTimer = setInterval(async () => {
    if (liveBusy) return;
    const b64 = captureFrame(video);
    if (!b64) return;
    liveBusy = true;
    try {
      const res = await fetch(`${API}/api/frame`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_b64: b64,
          session_id: sessionId,
          lm: document.getElementById("toggle-grid-lm")?.checked ? "grid" : "",
          engine: document.getElementById("toggle-mix-engine")?.checked ? "mix" : "",
        }),
      });
      if (!res.ok) return;
      const data = await res.json();
      document.getElementById("live-text").textContent = data.text || "…";
      document.getElementById("live-conf").textContent = (data.confidence || 0).toFixed(2);
      applyRoiFromFrame(data);
      if (data.mouth_crop_b64) {
        document.getElementById("mouth-crop").src = `data:image/jpeg;base64,${data.mouth_crop_b64}`;
      }
    } finally {
      liveBusy = false;
    }
  }, FRAME_MS);
};

document.getElementById("btn-live-stop").onclick = () => {
  if (liveTimer) clearInterval(liveTimer);
  liveTimer = null;
  liveCameraActive = false;
  releaseCameraIfIdle();
  refreshCameraUi();
};

function skipCurrentPrompt() {
  if (recordBusy) return;
  if (!recordPrompts.length) return;
  document.getElementById("record-status").textContent =
    "Skipped — you can come back to this prompt later.";
  for (let step = 1; step <= recordPrompts.length; step++) {
    const idx = (recordIndex + step) % recordPrompts.length;
    if (!recordDone.has(recordPrompts[idx].id)) {
      recordIndex = idx;
      renderRecordPrompt();
      return;
    }
  }
  renderRecordPrompt();
}

document.getElementById("btn-record-skip").onclick = skipCurrentPrompt;
document.getElementById("toggle-classic-cards").onchange = applyRecordMode;

function requireFaceToStart() {
  if (!recordCameraEnabled || !stream) {
    document.getElementById("record-status").textContent =
      "Click Enable camera, wait for the green face light, then press Start.";
    return false;
  }
  if (lastFaceOk) return true;
  document.getElementById("record-status").textContent =
    "Wait until the face light is green, then press Space.";
  return false;
}

function renderPassageSentence(sentences, index, elapsedSec, durationSec) {
  const sent = sentences[index];
  const currentEl = document.getElementById("passage-current");
  const upcomingEl = document.getElementById("passage-upcoming");
  const words = sent.text.split(/\s+/);
  const pause = (recordPassage && recordPassage.pause_sec) || 0.6;
  const speak = Math.max(0.05, durationSec - pause);
  const t = Math.min(elapsedSec, speak);
  const idx = Math.min(words.length - 1, Math.floor((t / speak) * words.length));
  currentEl.innerHTML = words
    .map((w, i) => {
      const cls = i < idx ? "word done" : i === idx ? "word on" : "word";
      return `<span class="${cls}">${w}</span>`;
    })
    .join(" ");
  upcomingEl.innerHTML = sentences
    .slice(index + 1, index + 4)
    .map((s, i) => `<div class="${i === 0 ? "next-line" : ""}">${s.text}</div>`)
    .join("");
}

async function startClassicCapture() {
  const prompt = currentPrompt();
  if (!prompt || recordDone.has(prompt.id)) {
    renderRecordPrompt();
    return;
  }
  const video = document.getElementById("cam-rec");
  if (!recordCameraEnabled || !stream) {
    document.getElementById("record-status").textContent =
      "Click Enable camera before recording.";
    return;
  }
  recordBusy = true;
  renderRecordPrompt();
  const cd = document.getElementById("record-countdown");
  const status = document.getElementById("record-status");
  const frames = [];
  let recordCapture = null;
  try {
    for (let i = 3; i >= 1; i--) {
      cd.textContent = String(i);
      await new Promise((r) => setTimeout(r, 1000));
    }
    const dur = prompt.duration_sec || captureDurationSec(prompt.text);
    cd.textContent = "Go";
    status.textContent = `Silently mouth the words (${dur.toFixed(1)}s)`;
    recordCapture = setInterval(() => {
      const b64 = captureFrame(video);
      if (b64) frames.push(b64);
    }, FRAME_MS);
    await new Promise((r) => setTimeout(r, Math.round(dur * 1000)));
    clearInterval(recordCapture);
    cd.textContent = "Saving…";
    const res = await fetch(`${API}/api/recording`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        transcript: prompt.text,
        frames_b64: frames,
        prompt_id: prompt.id,
      }),
    });
    const out = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = out.detail;
      const msg =
        typeof detail === "string"
          ? detail
          : (detail && detail.message) || "Save failed";
      status.textContent = `Retry this same prompt. ${msg}`;
      cd.textContent = "";
      return;
    }
    recordDone.add(prompt.id);
    persistDone();
    status.textContent = out.saved
      ? `Saved ${out.frames} frames`
      : "Saved";
    const next = firstIncompleteIndex();
    if (next >= 0) recordIndex = next;
    cd.textContent = "";
    renderRecordPrompt();
  } finally {
    if (recordCapture) clearInterval(recordCapture);
    recordBusy = false;
    renderRecordPrompt();
  }
}

async function startPassageCapture() {
  if (!recordPassage || !recordPassage.sentences || !recordPassage.sentences.length) {
    document.getElementById("record-status").textContent = "Passage failed to load.";
    return;
  }
  if (passageComplete()) {
    renderRecordPrompt();
    return;
  }
  const video = document.getElementById("cam-rec");
  if (!recordCameraEnabled || !stream) {
    document.getElementById("record-status").textContent =
      "Click Enable camera before recording.";
    return;
  }
  recordBusy = true;
  passageRunning = true;
  passageAbort = false;
  applyRecordMode();
  const cd = document.getElementById("record-countdown");
  const status = document.getElementById("record-status");
  const startBtn = document.getElementById("btn-record-start");
  startBtn.disabled = true;
  const sentences = recordPassage.sentences;
  const windows = [];
  let pending = [];
  let captureTimer = null;
  let t0 = 0;
  let sessionIdLocal = null;
  let uploading = Promise.resolve();

  const flushChunk = (frames) => {
    if (!frames.length || !sessionIdLocal) return Promise.resolve();
    uploading = uploading.then(async () => {
      const res = await fetch(`${API}/api/recording/chunk`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionIdLocal, frames }),
      });
      const data = await res.json().catch(() => ({}));
      applyRoiFromFrame(data);
      if (data.face_in_frame !== undefined) {
        faceStatusFromFrame({
          face_in_frame: data.face_in_frame,
          mouth_ok: data.mouth_ok,
          detector_ready: data.detector_ready !== false,
          crop_mode: data.crop_mode,
        });
      }
    });
    return uploading;
  };

  try {
    for (let i = 3; i >= 1; i--) {
      if (passageAbort) break;
      cd.textContent = String(i);
      await new Promise((r) => setTimeout(r, 1000));
    }
    if (passageAbort) return;
    const started = await fetch(`${API}/api/recording/session`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passage_id: recordPassage.id }),
    });
    const sess = await started.json();
    sessionIdLocal = sess.session_id;
    cd.textContent = "Go";
    status.textContent = "Silently mouth the passage — do not press Space unless you need to abort.";
    t0 = performance.now();
    captureTimer = setInterval(() => {
      const b64 = captureFrame(video);
      if (!b64) return;
      pending.push({ t_ms: performance.now() - t0, image_b64: b64 });
      if (pending.length >= CHUNK_FRAMES) {
        const chunk = pending.splice(0, CHUNK_FRAMES);
        flushChunk(chunk);
      }
    }, FRAME_MS);

    for (let i = 0; i < sentences.length; i++) {
      if (passageAbort) break;
      const sent = sentences[i];
      const dur = sent.duration_sec || captureDurationSec(sent.text);
      const tStart = performance.now() - t0;
      const tEndAt = tStart + dur * 1000;
      document.getElementById("record-progress").textContent =
        `${i + 1} / ${sentences.length} · ${formatDuration((recordPassage.duration_sec * 1000 - (performance.now() - t0)) / 1000)} left`;
      while (!passageAbort && performance.now() - t0 < tEndAt) {
        renderPassageSentence(sentences, i, (performance.now() - t0 - tStart) / 1000, dur);
        await new Promise((r) => setTimeout(r, 80));
      }
      windows.push({
        id: sent.id,
        text: sent.text,
        t_start_ms: tStart,
        t_end_ms: performance.now() - t0,
      });
    }
    if (captureTimer) clearInterval(captureTimer);
    captureTimer = null;
    if (pending.length) await flushChunk(pending.splice(0));
    await uploading;
    cd.textContent = "Saving…";
    const finish = await fetch(`${API}/api/recording/finish`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionIdLocal,
        sentences: windows,
        aborted: passageAbort,
      }),
    });
    const out = await finish.json().catch(() => ({}));
    if (!finish.ok) {
      const detail = out.detail;
      const msg =
        typeof detail === "string"
          ? detail
          : (detail && detail.message) || "Save failed";
      status.textContent = `Save failed. ${msg}`;
      cd.textContent = "";
      return;
    }
    if (!passageAbort) markPassageComplete();
    document.getElementById("record-complete").hidden = passageAbort;
    cd.textContent = "";
    status.textContent = passageAbort
      ? `Aborted — saved ${out.saved || 0} segments`
      : `Session complete — tell the chat you are done. Saved ${out.saved || 0} segments.`;
    renderRecordPrompt();
  } finally {
    if (captureTimer) clearInterval(captureTimer);
    passageRunning = false;
    recordBusy = false;
    applyRecordMode();
  }
}

document.getElementById("btn-record-start").onclick = async () => {
  if (recordBusy) return;
  if (recordMode === "passage" && passageComplete()) {
    renderRecordPrompt();
    return;
  }
  if (!requireFaceToStart()) return;
  if (recordMode === "classic") await startClassicCapture();
  else await startPassageCapture();
};

document.getElementById("btn-record-abort").onclick = () => {
  if (passageRunning) passageAbort = true;
};

document.addEventListener("keydown", (e) => {
  if (!document.getElementById("panel-record").classList.contains("active")) return;
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  if (e.code !== "Space" && e.code !== "Enter") return;
  e.preventDefault();
  if (passageRunning) {
    passageAbort = true;
    document.getElementById("record-status").textContent = "Aborting after this sentence…";
    return;
  }
  if (recordBusy) return;
  document.getElementById("btn-record-start").click();
});

const initialTab = new URLSearchParams(location.search).get("tab") || "live";
refreshCameraUi();
paintMouthLoop();
loadVisemes()
  .then(restoreRecordProgress)
  .then(() => setTab(initialTab));
