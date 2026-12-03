/* SilentSpeech UI — video only; never requests microphone */

const API = "";
const DONE_KEY = "silentspeech.record.done.v1";
let stream = null;
let liveTimer = null;
let sessionId = "web-" + Math.random().toString(36).slice(2);
let visemeData = null;
let recordPrompts = [];
let recordIndex = 0;
let recordDone = new Set();
let recordBusy = false;
let recordPreviewTimer = null;
let calVisemeDone = new Set();
let calTimer = null;

function captureDurationSec(text) {
  const words = (text || "").trim().split(/\s+/).filter(Boolean).length || 1;
  const raw = 1.2 + 0.45 * words;
  return Math.min(6, Math.max(3, raw));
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
  return stream;
}

function captureFrame(videoEl) {
  const w = videoEl.videoWidth;
  const h = videoEl.videoHeight;
  if (!w || !h) return null;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  c.getContext("2d").drawImage(videoEl, 0, 0);
  return c.toDataURL("image/jpeg", 0.85);
}

function setFaceStatus(kind, text) {
  const el = document.getElementById("record-face-status");
  const label = document.getElementById("record-face-status-text");
  if (!el || !label) return;
  el.classList.remove("ok", "warn", "err");
  if (kind) el.classList.add(kind);
  label.textContent = text;
}

function faceStatusFromFrame(data) {
  if (!data) {
    setFaceStatus("warn", "Waiting for camera frame…");
    return;
  }
  if (data.detector_ready === false) {
    setFaceStatus(
      "err",
      "Face detector not loaded — " + (data.detector_error || "MediaPipe model missing")
    );
    return;
  }
  if (data.face_in_frame && data.mouth_ok) {
    setFaceStatus("ok", "Face visible");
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

function renderRecordPrompt() {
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

function setTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === name);
  });
  document.querySelectorAll(".panel").forEach((p) => {
    p.classList.toggle("active", p.id === `panel-${name}`);
  });
  if (name === "calibrate") startCalLoop();
  if (name === "record") startRecordPreview();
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
  renderRecordPrompt();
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
  try {
    await getCamera(video);
  } catch (_) {
    document.getElementById("cal-status").textContent = "Camera blocked — allow video (no mic).";
    return;
  }
  if (calTimer) return;
  calTimer = setInterval(async () => {
    const b64 = captureFrame(video);
    if (!b64) return;
    const res = await fetch(`${API}/api/frame`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: b64, session_id: "calibrate" }),
    });
    const lastMetrics = await res.json();
    updateCalChecklist(lastMetrics);
  }, 400);
}

async function startRecordPreview() {
  const video = document.getElementById("cam-rec");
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
  try {
    await getCamera(video);
  } catch (_) {
    setFaceStatus("err", "Camera off — allow video (no microphone)");
    document.getElementById("record-status").textContent =
      "Camera blocked — allow video (no microphone).";
    return;
  }
  if (recordPreviewTimer) return;
  recordPreviewTimer = setInterval(async () => {
    if (!document.getElementById("panel-record").classList.contains("active")) return;
    if (recordBusy) return;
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
    const data = await res.json();
    faceStatusFromFrame(data);
    if (data.mouth_crop_b64) {
      document.getElementById("record-mouth-crop").src =
        `data:image/jpeg;base64,${data.mouth_crop_b64}`;
    }
  }, 400);
}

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
  await getCamera(video);
  await fetch(`${API}/api/session/${sessionId}/reset`, { method: "POST" });
  if (liveTimer) clearInterval(liveTimer);
  liveTimer = setInterval(async () => {
    const b64 = captureFrame(video);
    if (!b64) return;
    const res = await fetch(`${API}/api/frame`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: b64, session_id: sessionId }),
    });
    const data = await res.json();
    document.getElementById("live-text").textContent = data.text || "…";
    document.getElementById("live-conf").textContent = (data.confidence || 0).toFixed(2);
    if (data.mouth_crop_b64) {
      document.getElementById("mouth-crop").src = `data:image/jpeg;base64,${data.mouth_crop_b64}`;
    }
  }, 200);
};

document.getElementById("btn-live-stop").onclick = () => {
  if (liveTimer) clearInterval(liveTimer);
  liveTimer = null;
};

let recordFrames = [];
let recordCapture = null;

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

document.getElementById("btn-record-start").onclick = async () => {
  if (recordBusy) return;
  const prompt = currentPrompt();
  if (!prompt || recordDone.has(prompt.id)) {
    renderRecordPrompt();
    return;
  }
  const video = document.getElementById("cam-rec");
  try {
    await getCamera(video);
  } catch (_) {
    document.getElementById("record-status").textContent =
      "Camera blocked — allow video (no microphone).";
    return;
  }
  recordBusy = true;
  renderRecordPrompt();
  const cd = document.getElementById("record-countdown");
  const status = document.getElementById("record-status");
  recordFrames = [];
  try {
    for (let i = 3; i >= 1; i--) {
      cd.textContent = String(i);
      await new Promise((r) => setTimeout(r, 1000));
    }
    const dur = prompt.duration_sec || captureDurationSec(prompt.text);
    cd.textContent = "Go";
    status.textContent = `Silently mouth the words (${dur.toFixed(1)}s)`;
    clearInterval(recordCapture);
    recordCapture = setInterval(() => {
      const b64 = captureFrame(video);
      if (b64) recordFrames.push(b64);
    }, 40);
    await new Promise((r) => setTimeout(r, Math.round(dur * 1000)));
    clearInterval(recordCapture);
    cd.textContent = "Saving…";
    const res = await fetch(`${API}/api/recording`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        transcript: prompt.text,
        frames_b64: recordFrames,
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
    recordBusy = false;
    renderRecordPrompt();
  }
};

document.addEventListener("keydown", (e) => {
  if (!document.getElementById("panel-record").classList.contains("active")) return;
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  if (recordBusy) return;
  if (e.code === "Space" || e.code === "Enter") {
    e.preventDefault();
    document.getElementById("btn-record-start").click();
  }
});

const initialTab = new URLSearchParams(location.search).get("tab") || "record";
loadVisemes()
  .then(restoreRecordProgress)
  .then(() => setTab(initialTab));
