/* SilentSpeech UI — video only; never requests microphone */

const API = "";
let stream = null;
let liveTimer = null;
let sessionId = "web-" + Math.random().toString(36).slice(2);
let visemeData = null;
let recordSentences = [];
let recordIndex = 0;
let calVisemeDone = new Set();

async function getCamera(videoEl) {
  if (stream) return stream;
  stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  videoEl.srcObject = stream;
  await videoEl.play();
  return stream;
}

function captureFrame(videoEl) {
  const c = document.createElement("canvas");
  c.width = videoEl.videoWidth || 640;
  c.height = videoEl.videoHeight || 480;
  c.getContext("2d").drawImage(videoEl, 0, 0);
  return c.toDataURL("image/jpeg", 0.85);
}

function setTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === name);
  });
  document.querySelectorAll(".panel").forEach((p) => {
    p.classList.toggle("active", p.id === `panel-${name}`);
  });
}

document.querySelectorAll(".tabs button").forEach((btn) => {
  btn.addEventListener("click", () => setTab(btn.dataset.tab));
});

async function loadVisemes() {
  const r = await fetch(`${API}/api/visemes`);
  visemeData = await r.json();
  recordSentences = visemeData.recording_sentences || [];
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
  document.getElementById("record-prompt").textContent =
    recordSentences[recordIndex] || "(no prompts)";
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

let calTimer = null;
async function startCalLoop() {
  const video = document.getElementById("cam-cal");
  await getCamera(video);
  let lastMetrics = {};
  calTimer = setInterval(async () => {
    const b64 = captureFrame(video);
    const res = await fetch(`${API}/api/frame`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: b64, session_id: "calibrate" }),
    });
    lastMetrics = await res.json();
    updateCalChecklist(lastMetrics);
  }, 400);
}

document.getElementById("btn-save-cal").onclick = async () => {
  const video = document.getElementById("cam-cal");
  const b64 = captureFrame(video);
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

document.getElementById("btn-record-next").onclick = () => {
  recordIndex = (recordIndex + 1) % recordSentences.length;
  document.getElementById("record-prompt").textContent = recordSentences[recordIndex];
};

document.getElementById("btn-record-start").onclick = async () => {
  const video = document.getElementById("cam-rec");
  await getCamera(video);
  const prompt = recordSentences[recordIndex];
  const cd = document.getElementById("record-countdown");
  recordFrames = [];
  for (let i = 3; i >= 1; i--) {
    cd.textContent = String(i);
    await new Promise((r) => setTimeout(r, 1000));
  }
  cd.textContent = "Go";
  clearInterval(recordCapture);
  recordCapture = setInterval(() => {
    const b64 = captureFrame(video);
    recordFrames.push(b64);
  }, 40);
  await new Promise((r) => setTimeout(r, 4000));
  clearInterval(recordCapture);
  cd.textContent = "";
  const res = await fetch(`${API}/api/recording`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      transcript: prompt,
      frames_b64: recordFrames,
      prompt_id: `rec-${recordIndex}`,
    }),
  });
  const out = await res.json();
  document.getElementById("record-status").textContent = out.saved
    ? `Saved ${out.frames} frames → ${out.saved}`
    : "Save failed";
};

loadVisemes().then(startCalLoop);