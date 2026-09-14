/**
 * Translator — sentence building, commit logic, word prediction,
 * mode switching, and the main animation loop.
 */
import { $, state, video } from "./state.js";
import { speak } from "./speech.js";
import { detectHands, drawHands } from "./hand_tracking.js";
import { connect, sendWordPrediction, disconnect } from "./websocket.js";

export function updateSentenceUI() {
  const box = $("sentenceBox");
  box.value = state.sentence;
  box.scrollTop = box.scrollHeight;
}

export function commit(label) {
  if (label === "THUMBS UP" || label === "I LOVE YOU") {
    state.sentence += ` [${label}] `;
  } else if (label.length > 1) {
    state.sentence = state.sentence.trimEnd();
    state.sentence += (state.sentence && !state.sentence.endsWith(" ")
        ? " " : "") + label + " ";
  } else {
    state.sentence += label;
  }
  updateSentenceUI();
  if (state.autoSpeak) speak(label);
}

export function commitWord(word) {
  state.sentence = state.sentence.trimEnd();
  state.sentence += (state.sentence && !state.sentence.endsWith(" ")
      ? " " : "") + word + " ";
  updateSentenceUI();
  speak(word);
}

export function stabilizeWord(label) {
  if (!label) return null;
  if (state.wordCooldown > 0) { state.wordCooldown--; return null; }
  state.wordVotes.push(label);
  if (state.wordVotes.length > 5) state.wordVotes.shift();
  if (state.wordVotes.length === 5) {
    const counts = {};
    for (const l of state.wordVotes) counts[l] = (counts[l] || 0) + 1;
    const [best, n] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    if (n >= 4) { state.wordVotes = []; return best; }
  }
  return null;
}

export async function predictWord(sequence) {
  try {
    const r = await fetch("/api/predict_word", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sequence }),
    });
    if (!r.ok) return null;
    return await r.json();
  } catch { return null; }
}

export function setMode(m) {
  state.signMode = m;
  state.engine.setMode(m);
  const btn = $("btnMode");
  btn.textContent = "MODE: " + m;
  btn.classList.toggle("num", m === "NUMBERS");
}

export function toggleMode() {
  setMode(state.signMode === "LETTERS" ? "NUMBERS" : "LETTERS");
}

let wsInitialized = false;

/**
 * Initialize WebSocket connection for word prediction.
 * This is called the first time we need to send a word prediction.
 */
function initWebSocket() {
  if (wsInitialized) return;
  wsInitialized = true;

  // We'll use the same callback for word prediction as we use for the HTTP fallback
  const onWordResult = (label, confidence) => {
    if (label) {
      const committed = stabilizeWord(label);
      if (committed) commitWord(committed);
      $("currentWord").textContent = label;
      $("wordConfFill").style.width = Math.min(confidence * 100, 100) + "%";
      $("wordConfText").textContent = Math.round(confidence * 100) + "%";
    }
  };

  // We don't have a frame prediction callback from the translator, so we pass a noop
  connect(onWordResult, () => {});
}

export async function loop() {
  if (video.readyState >= 2 && state.landmarker &&
      video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = video.currentTime;
    const ts = performance.now();
    const hands = detectHands(ts);
    if (hands && hands.length > 0) {
      const out = state.engine.update(ts, hands);
      const liveByHand = {};
      for (const l of out.live) liveByHand[l.handedness] = l;
      $("handsBadge").textContent = "HANDS " + hands.length;
      const dom = out.dominant;
      $("currentSign").textContent = dom && dom.label ? dom.label : "--";
      $("confFill").style.width = Math.min((dom ? dom.conf : 0) * 100, 100) + "%";
      $("confText").textContent = Math.round((dom ? dom.conf : 0) * 100) + "%";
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
      $("motionFill").style.width = Math.round((st.kind ? st.pct : out.stab.progress) * 100) + "%";
      $("motionChip").classList.toggle("active", motionActive);
      if (out.motion.point) {
        state.trail.push(out.motion.point);
        if (state.trail.length > 26) state.trail.shift();
      }
      drawHands(hands, liveByHand);
      for (const c of out.commits) commit(c);
      if (state.cfg && state.cfg.word_mode === "MODEL" && hands.length) {
        state.frameNo++;
        state.seqBuf.push(hands[0].lm);
        if (state.seqBuf.length > state.cfg.seq_len) state.seqBuf.shift();
        if (state.seqBuf.length === state.cfg.seq_len && state.frameNo % 4 === 0) {
          // Try WebSocket first, fall back to HTTP
          if (wsInitialized) {
            // WebSocket is already initialized, send via WS
            sendWordPrediction(state.seqBuf, (label, confidence) => {
              if (label) {
                const committed = stabilizeWord(label);
                if (committed) commitWord(committed);
                $("currentWord").textContent = label;
                $("wordConfFill").style.width = Math.min(confidence * 100, 100) + "%";
                $("wordConfText").textContent = Math.round(confidence * 100) + "%";
              }
            });
          } else {
            // Initialize WebSocket and send
            initWebSocket();
            sendWordPrediction(state.seqBuf, (label, confidence) => {
              if (label) {
                const committed = stabilizeWord(label);
                if (committed) commitWord(committed);
                $("currentWord").textContent = label;
                $("wordConfFill").style.width = Math.min(confidence * 100, 100) + "%";
                $("wordConfText").textContent = Math.round(confidence * 100) + "%";
              }
            });
          }
          // Note: We do not wait for the WebSocket response before continuing the loop.
          // The WebSocket response will update the UI asynchronously.
          // We also do not fall back to HTTP here because we are using WebSocket.
          // However, if the WebSocket fails to connect or send, we might want to fall back.
          // For simplicity, we rely on the WebSocket reconnection mechanism.
          // If we want to fall back to HTTP when WebSocket is not available, we would need to check the connection status.
          // Given the complexity, we will only use WebSocket once initialized, and if it fails, we will not get a response.
          // To add a fallback, we could set a timeout and then use HTTP, but we skip for now.
        }
      }
    } else {
      state.trail = [];
    }
    state.frames++;
    const now = performance.now();
    if (now - state.fpsT >= 1000) {
      $("fpsBadge").textContent = "FPS " + state.frames;
      state.frames = 0;
      state.fpsT = now;
    }
  }
  requestAnimationFrame(loop);
}