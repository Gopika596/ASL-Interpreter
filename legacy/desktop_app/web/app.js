import { FilesetResolver, HandLandmarker } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
import { ASLEngine, GUIDE_GROUPS } from "./asl_engine.js";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/" +
  "hand_landmarker/float16/1/hand_landmarker.task";

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay");
const ctx = overlay.getContext("2d");

// Everything runs locally: MediaPipe finds the hands, asl_engine.js
// classifies them frame-by-frame in the browser (no server round-trip).
let landmarker = null, cfg = null;
let sentence = "", autoSpeak = false;
let signMode = "LETTERS";
const engine = new ASLEngine(signMode);
let seqBuf = [], wordVotes = [], wordCooldown = 0, frameNo = 0;
let lastVideoTime = -1, frames = 0, fpsT = performance.now();
let trail = [];   // recent palm centres of the dominant hand (motion HUD)

// Exponential smoothing of landmarks: removes MediaPipe jitter so poses
// classify stably and circles/zig-zags come out as clean curves.
const emaMap = new Map();       // handedness -> smoothed [21][3]
const emaWorld = new Map();     // handedness -> smoothed world [21][3]
const EMA_A = 0.45;             // weight of the newest sample
function emaSmooth(arr, map, key) {
  const prev = map.get(key);
  if (!prev || prev.length !== arr.length) {
    map.set(key, arr.map((q) => [...q]));
    return arr;
  }
  for (let i = 0; i < arr.length; i++) {
    for (let d = 0; d < 3; d++) {
      prev[i][d] = prev[i][d] * (1 - EMA_A) + arr[i][d] * EMA_A;
    }
  }
  return prev.map((q) => [...q]);
}

const CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],[0,17]
];

function updateSentenceUI() {
  const box = $("sentenceBox");
  box.value = sentence;
  box.scrollTop = box.scrollHeight;
}

function speak(text) {
  if (!text.trim()) return;
  const u = new SpeechSynthesisUtterance(text);
  u.lang = $("langSelect").value || "en-US";
  speechSynthesis.cancel();
  speechSynthesis.speak(u);
}

function commit(label) {
  if (label === "THUMBS UP" || label === "I LOVE YOU") {
    sentence += ` [${label}] `;
  } else if (label.length > 1) {          // word sign -> spaced word
    sentence = sentence.trimEnd();
    sentence += (sentence && !sentence.endsWith(" ") ? " " : "") +
                label + " ";
  } else {                                // single letter / digit
    sentence += label;
  }
  updateSentenceUI();
  if (autoSpeak) speak(label);
}

function commitWord(word) {
  sentence = sentence.trimEnd();
  sentence += (sentence && !sentence.endsWith(" ") ? " " : "") + word + " ";
  updateSentenceUI();
  speak(word);
}

// Optional: server-side LSTM word model (if one has been trained).
async function predictWord(sequence) {
  try {
    const r = await fetch("/api/predict_word", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sequence })
    });
    if (!r.ok) return null;
    return await r.json();
  } catch { return null; }
}

function stabilizeWord(label) {
  if (!label) return null;
  if (wordCooldown > 0) { wordCooldown--; return null; }
  wordVotes.push(label);
  if (wordVotes.length > 5) wordVotes.shift();
  if (wordVotes.length === 5) {
    const counts = {};
    for (const l of wordVotes) counts[l] = (counts[l] || 0) + 1;
    const [best, n] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    if (n >= 4) { wordVotes = []; wordCooldown = 20; return best; }
  }
  return null;
}

const HAND_COLORS = { Right: "#00e5ff", Left: "#ff2e88" };

function drawHands(hands, liveByHand) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  // fading motion trail of the dominant hand's palm centre
  if (trail.length > 1) {
    ctx.lineWidth = 3;
    for (let i = 1; i < trail.length; i++) {
      ctx.strokeStyle =
        `rgba(255,200,87,${(i / trail.length * 0.8).toFixed(2)})`;
      ctx.beginPath();
      ctx.moveTo(trail[i - 1].x * overlay.width,
                 trail[i - 1].y * overlay.height);
      ctx.lineTo(trail[i].x * overlay.width,
                 trail[i].y * overlay.height);
      ctx.stroke();
    }
  }

  for (const h of hands) {
    const col = HAND_COLORS[h.handedness] || "#00e5ff";
    ctx.lineWidth = 3; ctx.strokeStyle = col; ctx.fillStyle = col;
    for (const [a, b] of CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(h.lm[a][0] * overlay.width, h.lm[a][1] * overlay.height);
      ctx.lineTo(h.lm[b][0] * overlay.width, h.lm[b][1] * overlay.height);
      ctx.stroke();
    }
    for (let i = 0; i < h.lm.length; i++) {
      ctx.beginPath();
      ctx.arc(h.lm[i][0] * overlay.width, h.lm[i][1] * overlay.height,
              i === 0 ? 6 : 4, 0, Math.PI * 2);
      ctx.fill();
    }
    // live reading beside the wrist
    const live = liveByHand[h.handedness];
    if (live && live.label) {
      ctx.font = "600 20px Rajdhani, sans-serif";
      ctx.fillStyle = col;
      ctx.fillText(live.label,
                   h.lm[0][0] * overlay.width + 14,
                   h.lm[0][1] * overlay.height - 10);
    }
  }
}

async function loop() {
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const res = landmarker.detectForVideo(video, performance.now());
    const raw = [];
    const n = res && res.landmarks ? res.landmarks.length : 0;
    for (let i = 0; i < n; i++) {
      raw.push({
        lm: res.landmarks[i].map((p) => [p.x, p.y, p.z]),
        wl: res.worldLandmarks && res.worldLandmarks[i]
              ? res.worldLandmarks[i].map((p) => [p.x, p.y, p.z])
              : null,
        handedness:
          (res.handedness && res.handedness[i] &&
           res.handedness[i][0] && res.handedness[i][0].categoryName) ||
          "Right",
      });
    }
    // Smooth image coords (motion paths) and world coords (shape math)
    const hands = raw.map((h) => ({
      handedness: h.handedness,
      lm: emaSmooth(h.lm, emaMap, h.handedness),
      wl: h.wl ? emaSmooth(h.wl, emaWorld, h.handedness + "_w") : null,
    }));

    const out = engine.update(performance.now(), hands);

    // live per-hand badges
    const liveByHand = {};
    for (const l of out.live) liveByHand[l.handedness] = l;
    $("handsBadge").textContent = "HANDS " + hands.length;

    // dominant-hand current sign + confidence
    const dom = out.dominant;
    $("currentSign").textContent = dom && dom.label ? dom.label : "--";
    $("confFill").style.width =
      Math.min((dom ? dom.conf : 0) * 100, 100) + "%";
    $("confText").textContent =
      Math.round((dom ? dom.conf : 0) * 100) + "%";

    // motion HUD (+ hold-to-type progress when no motion is building)
    const st = out.motion.status || { kind: null, pct: 0 };
    let motionText = out.motion.shape || "idle";
    let motionActive = false;
    if (st.kind === "circle") {
      motionText = `circle ${Math.round(st.pct * 100)}% (${st.dir})`;
      motionActive = true;
    } else if (st.kind === "help") {
      motionText = `lift ${Math.round(st.pct * 100)}%`;
      motionActive = true;
    } else if (out.stab.progress > 0.12) {
      motionText = `hold ${Math.round(out.stab.progress * 100)}%`;
      motionActive = out.stab.progress > 0.45;
    }
    $("motionText").textContent = motionText;
    $("motionFill").style.width =
      Math.round((st.kind ? st.pct : out.stab.progress) * 100) + "%";
    $("motionChip").classList.toggle("active", motionActive);

    // trail follows the engine's tracked point (pinky tip for J, index
    // tip for Z, wrist/palm otherwise) so the HUD matches the motion
    if (hands.length) {
      const pt = out.motion.point ||
        (() => {
          const dh =
            hands.find((h) => h.handedness === dom?.handedness) || hands[0];
          return { x: (dh.lm[0][0] + dh.lm[9][0]) / 2,
                   y: (dh.lm[0][1] + dh.lm[9][1]) / 2 };
        })();
      trail.push(pt);
      if (trail.length > 26) trail.shift();
    } else {
      trail = [];
    }

    drawHands(hands, liveByHand);

    // commits: letters/digits + motion & two-hand words
    for (const c of out.commits) commit(c);

    // optional trained word model (server-side LSTM)
    if (cfg && cfg.word_mode === "MODEL" && hands.length) {
      frameNo++;
      seqBuf.push(hands[0].lm);
      if (seqBuf.length > cfg.seq_len) seqBuf.shift();
      if (seqBuf.length === cfg.seq_len && frameNo % 4 === 0) {
        const wout = await predictWord(seqBuf);
        if (wout && wout.label) {
          const committed = stabilizeWord(wout.label);
          if (committed) commitWord(committed);
          $("currentWord").textContent = wout.label;
          $("wordConfFill").style.width =
            Math.min(wout.confidence * 100, 100) + "%";
          $("wordConfText").textContent =
            Math.round(wout.confidence * 100) + "%";
        }
      }
    }

    frames++;
    const now = performance.now();
    if (now - fpsT >= 1000) {
      $("fpsBadge").textContent = "FPS " + frames;
      frames = 0; fpsT = now;
    }
  }
  requestAnimationFrame(loop);
}

function renderGuide() {
  const host = $("guideGroups");
  host.innerHTML = GUIDE_GROUPS.map((grp) => `
    <div class="guide-group">
      <h3>${grp.name}</h3>
      <ul class="gesture-list">
        ${grp.items.map((g) =>
          `<li><b>${g[0]}</b><span>${g[1]}</span></li>`).join("")}
      </ul>
    </div>`).join("");
}

function sizeCanvas() {
  overlay.width = video.clientWidth || 1280;
  overlay.height = video.clientHeight || 720;
}

async function startCamera() {
  // Some drivers/apps hold cams exclusively; progressively relax constraints.
  const attempts = [
    { video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false },
    { video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
    { video: true, audio: false }
  ];
  let lastErr;
  for (const c of attempts) {
    try {
      return await navigator.mediaDevices.getUserMedia(c);
    } catch (e) {
      lastErr = e;
      if (e.name === "NotAllowedError") throw e; // permission denied: no point retrying
    }
  }
  throw lastErr;
}

function showRetry(message) {
  $("camStatus").style.display = "";
  $("camStatus").innerHTML =
    `${message}<br><a href="#" onclick="location.reload()" ` +
    `style="color:#00e5ff">RETRY</a>`;
}

function setMode(m) {
  signMode = m;
  engine.setMode(m);
  $("btnMode").textContent = "MODE: " + m;
  $("btnMode").classList.toggle("num", m === "NUMBERS");
}

function toggleMode() {
  setMode(signMode === "LETTERS" ? "NUMBERS" : "LETTERS");
}

async function loadDatasetStatus() {
  try {
    const ds = await (await fetch("/api/dataset_status")).json();
    $("dsPlanned").textContent = ds.planned;
    $("dsClips").textContent = `${ds.downloaded} / ${ds.planned}`;
    $("dsWords").textContent = ds.words;
    $("dsSeqs").textContent = ds.sequences;
    $("dsClipBar").style.width =
      (ds.planned ? Math.min(100, 100 * ds.downloaded / ds.planned) : 0) + "%";
    $("dsPlanBar").style.width = "100%";
  } catch { /* dashboard is non-critical */ }
}

// ---- sign dictionary panel -------------------------------------------
let dictData = null;
const dictPanel = $("dictPanel"), dictList = $("dictList"),
      dictSearch = $("dictSearch");

function renderDict() {
  const q = (dictSearch.value || "").trim().toLowerCase();
  const items = (dictData || []).filter((s) =>
    !q || s.label.toLowerCase().includes(q) ||
    s.how.toLowerCase().includes(q) || s.category.toLowerCase().includes(q));
  if (!items.length) {
    dictList.innerHTML = '<p class="hint">No sign matches that search.</p>';
    return;
  }
  let html = "", lastCat = null;
  for (const s of items) {
    if (s.category !== lastCat) {
      html += `<div class="dict-cat">${s.category}</div>`;
      lastCat = s.category;
    }
    html += `<div class="dict-item"><b>${s.label}</b><span>${s.how}</span></div>`;
  }
  dictList.innerHTML = html;
}

async function openDict() {
  dictPanel.classList.add("open");
  if (!dictData) {
    try {
      const r = await fetch("/api/dictionary");
      if (!r.ok) throw new Error("HTTP " + r.status);
      const j = await r.json();
      dictData = j.signs;
    } catch {
      // Offline / older server: fall back to the engine's built-in table
      // so the dictionary is NEVER unavailable.
      dictData = GUIDE_GROUPS.flatMap((g) =>
        g.items.map((it) => ({
          label: it[0],
          category: g.name.replace(" // hold steady", ""),
          how: it[1],
        })));
    }
  }
  renderDict();
}


async function init() {
  renderGuide();
  setMode("LETTERS");

  try { cfg = await (await fetch("/api/status")).json(); } catch { cfg = null; }

  // optional trained word model status
  if (cfg && cfg.word_mode === "MODEL") {
    $("wordBadge").textContent = `WORDS: ${cfg.words.length}`;
    $("wordBadge").className = "badge word-on";
    $("wordSection").style.display = "";
    $("wordList").innerHTML =
      cfg.words.map((w) => `<span class="chip">${w}</span>`).join("") +
      `<p class="hint">Perform a trained word sign; it is added to
       the sentence automatically.</p>`;
  } else {
    $("wordBadge").textContent = "WORDS: rules";
    $("wordBadge").className = "badge";
    $("wordList").innerHTML =
      `<p class="hint">Built-in motion + two-hand words are always active.
       Train the LSTM for more:
       <code>py main.py collect --word HELLO</code> &rarr;
       <code>py main.py train</code>.</p>`;
  }

  const visionSet = await FilesetResolver.forVisionTasks(WASM);
  landmarker = await HandLandmarker.createFromOptions(visionSet, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.6,
    minTrackingConfidence: 0.5
  });

  const stream = await startCamera();
  video.srcObject = stream;
  await video.play();
  sizeCanvas();
  window.addEventListener("resize", sizeCanvas);
  $("camStatus").style.display = "none";
  requestAnimationFrame(loop);
}

// Friendly messages for the two common failures
function cameraErrorMessage(err) {
  if (err && (err.name === "NotAllowedError" || err.name === "SecurityError")) {
    return "Camera permission denied - allow camera in the address bar.";
  }
  if (err && (err.name === "NotReadableError" || err.name === "TrackStartError")) {
    return "Camera is held by another app. Close Zoom/Teams/Camera/duplicate tabs, then RETRY.";
  }
  return "Camera error: " + (err && err.message ? err.message : "unknown");
}

$("btnSpace").onclick = () => { sentence += " "; updateSentenceUI(); };
$("btnBack").onclick = () => { sentence = sentence.slice(0, -1); updateSentenceUI(); };
$("btnClear").onclick = () => { sentence = ""; updateSentenceUI(); };
$("btnSpeak").onclick = () => speak(sentence);
$("btnAuto").onclick = (e) => {
  autoSpeak = !autoSpeak;
  e.target.textContent = autoSpeak ? "\u{1F50A} Auto-speak: ON" : "\u{1F507} Auto-speak: OFF";
};
$("btnMode").onclick = toggleMode;
$("btnDict").onclick = openDict;
$("dictClose").onclick = () => dictPanel.classList.remove("open");
dictSearch.addEventListener("input", renderDict);
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "Escape") { dictPanel.classList.remove("open"); return; }
  if (e.key === " ") { e.preventDefault(); sentence += " "; updateSentenceUI(); }
  else if (e.key === "Backspace") { sentence = sentence.slice(0, -1); updateSentenceUI(); }
  else if (e.key === "Enter") speak(sentence);
  else if (e.key.toLowerCase() === "c") { sentence = ""; updateSentenceUI(); }
  else if (e.key.toLowerCase() === "t") $("btnAuto").click();
  else if (e.key.toLowerCase() === "n") toggleMode();
});

init().catch(err => {
  console.error(err);
  showRetry(cameraErrorMessage(err));
});
loadDatasetStatus();
setInterval(loadDatasetStatus, 15000);   // refresh pipeline progress


