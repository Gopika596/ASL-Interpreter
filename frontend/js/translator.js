/**
 * Translator � sentence building, commit logic, word prediction,
 * mode switching, and the main animation loop.
 */
import { $, state, video, emaMap, emaWorld } from "./state.js";
import { validWordSequence } from './sequence_guard.js';
import {holisticReady,processHolistic,resetHolistic} from './holistic_live.js';
import { speak } from "./speech.js";
import { detectHands, drawHands } from "./hand_tracking.js";
import { connect, sendWordPrediction, disconnect, invalidatePendingWordResult } from "./websocket.js";
import { voteWord, resetVoteState, shouldResetAfterHandLoss } from "./voting.js";
import { commitWord as commitAcceptedWord, isPresentationWord } from "./word_output.js";

export function updateSentenceUI() {
  const box = $("sentenceBox");
  box.value = state.sentence;
  box.scrollTop = box.scrollHeight;
}

export function commit(label) {
  document.dispatchEvent(new CustomEvent('signlang:commit', {detail:{label,source:'gesture'}}));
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
  if (!isPresentationWord(word)) return;
  document.dispatchEvent(new CustomEvent('signlang:commit', {detail:{label:word,source:'word'}}));
  commitAcceptedWord(word, { state, updateSentenceUI, speak });
}

export function stabilizeWord(label) {
  if (!isPresentationWord(label)) label = null;
  // Delegate to the pure, unit-tested state machine in voting.js.
  // Preserve its visible stable label as well as commit/cooldown behavior.
  const result = voteWord(label, state.vote);
  state.vote = result.state;
  return result;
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
  if(!['LETTERS','NUMBERS','WORDS'].includes(m))throw new Error('Unknown recognition mode');
  resetHolistic();
  state.signMode = m;
  state.engine.setMode(m==='WORDS'?'LETTERS':m);
  const btn = $("btnMode");
  btn.textContent = "MODE: " + m;
  btn.classList.toggle("num", m === "NUMBERS");
}

export function toggleMode() {
  const modes=['LETTERS','NUMBERS','WORDS'];setMode(modes[(modes.indexOf(state.signMode)+1)%3]);
}

let wsInitialized = false;
const zeroHandFrame = () =>
  Array.from({ length: 21 }, () => [0, 0, 0]);
const leftSequence = [];
const rightSequence = [];
let wordBufferStarted = false;
let wordHandsPresent = false;
let wordPredictionCooldown = false;
let wordPredictionTimeout = null;

function appendWordFrame(hands) {
  const byHand = { Left: null, Right: null };
  for (const hand of hands || []) byHand[hand.handedness] = hand.lm;

  leftSequence.push(byHand.Left || zeroHandFrame());
  rightSequence.push(byHand.Right || zeroHandFrame());
  if (leftSequence.length > 30) leftSequence.shift();
  if (rightSequence.length > 30) rightSequence.shift();
}

function resetSequenceBuffers() {
  // Reset only the per-prediction sequence-accumulation state for the next
  // cycle.  Deliberately does NOT touch wordPredictionCooldown /
  // wordPredictionTimeout so that the 2-second cooldown set in loop()
  // survives across prediction responses and prevents rapid-fire sends.
  leftSequence.length = 0;
  rightSequence.length = 0;
  wordBufferStarted = false;
}

function clearWordBuffers() {
  // Full reset: used on hand-loss / disconnect so stale votes cannot fire.
  resetSequenceBuffers();
  wordPredictionCooldown = false;
  if (wordPredictionTimeout) {
    clearTimeout(wordPredictionTimeout);
    wordPredictionTimeout = null;
  }
  state.vote = resetVoteState();
}

export function resetValidationAttempt() {
  resetHolistic();
  invalidatePendingWordResult();
  clearWordBuffers();
  state.engine = new state.engine.constructor(state.signMode, state.engine.options);
  emaMap.clear(); emaWorld.clear(); state.trail = [];
}

function isSequenceValid() {
  return validWordSequence(leftSequence, rightSequence);
}

function handleWordResult(label, confidence) {
  // A prediction can arrive after its sampled hand has left the frame.
  if (!wordHandsPresent || state.signMode !== 'WORDS') return;
  document.dispatchEvent(new CustomEvent('signlang:word-result', {detail:{ts:performance.now(),label,confidence}}));
  const { committed, displayed } = stabilizeWord(label);
  if (committed) commitWord(committed);
  // Keep the displayed word aligned with the same temporal consensus used
  // for sentence commits and speech. Raw per-window candidates stay hidden.
  $("currentSign").textContent = displayed || "Sign not recognized";
  $("currentSign").classList.toggle("status", !displayed);
  $("confFill").style.width = Math.min(confidence * 100, 100) + "%";
  $("confText").textContent = Math.round(confidence * 100) + "%";
  // Reset accumulation while preserving the configured vote state and latch.
  resetSequenceBuffers();
}

/**
 * Initialize WebSocket connection for word prediction.
 * This is called the first time we need to send a word prediction.
 */
function initWebSocket() {
  if (wsInitialized) return;
  wsInitialized = true;

  // We'll use the same callback for word prediction as we use for the HTTP fallback
  connect(handleWordResult, () => {});
}

export async function loop() {
  if (video.readyState >= 2 && state.landmarker &&
      video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = video.currentTime;
    const ts = performance.now();
    const hands = detectHands(ts);
    if(holisticReady() && state.signMode==='WORDS')processHolistic(ts,hands||[],commitWord);
    document.dispatchEvent(new CustomEvent('signlang:frame', {detail:{ts,
      video_time:video.currentTime, width:video.videoWidth, height:video.videoHeight,
      mode:state.signMode, hands:hands || []}}));
    if (hands && hands.length > 0) {
      const returningHand = !wordHandsPresent;
      wordHandsPresent = true;
      if (returningHand) {
        $("currentSign").textContent = "Sign not recognized";
        $("currentSign").classList.add("status");
        $("confFill").style.width = "0%";
        $("confText").textContent = "0%";
      }
      const out = state.engine.update(ts, hands);
      const liveByHand = {};
      // The skeleton annotation follows the same confirmed output as the main
      // display; raw per-frame candidates must not flicker beside the wrist.
      if (out.confirmed && out.dominant && state.signMode!=='WORDS') {
        liveByHand[out.dominant.handedness]={label:out.confirmed};
      }
      $("handsBadge").textContent = "HANDS " + hands.length;
      const dom = out.dominant;
      if (state.signMode !== 'WORDS') {
      $("currentSign").textContent = out.confirmed || (dom && dom.label ? "Hold to confirm" : "Sign not recognized");
      $("currentSign").classList.toggle("status", !(dom && dom.label));
      $("confFill").style.width = Math.min((dom ? dom.conf : 0) * 100, 100) + "%";
      $("confText").textContent = Math.round((dom ? dom.conf : 0) * 100) + "%";
      }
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
        motionText = out.stab.progress === 1 ? 'Confirmed' : `Hold to confirm ${Math.round(out.stab.progress * 100)}%`;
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
      if(state.signMode!=='WORDS')for (const c of out.commits) commit(c);
      if (state.signMode==='WORDS' && !holisticReady() && state.cfg && state.cfg.word_mode === "MODEL") {
        state.frameNo++;
        if (!wordBufferStarted) wordBufferStarted = true;
        appendWordFrame(hands);
        if (leftSequence.length === 30 && !wordPredictionCooldown && isSequenceValid()) {
          if (!wsInitialized) initWebSocket();
          const emitted = sendWordPrediction({
            left: leftSequence,
            right: rightSequence,
          });
          // Arm the client-side window only on a real emit. If the socket is
          // disconnected or a request is already in flight, sendWordPrediction
          // drops the sequence and arming anyway would burn 2s of cadence on
          // a prediction that was never sent.
          if (emitted) {
            document.dispatchEvent(new CustomEvent('signlang:word-window', {
              detail:{ts,left:leftSequence,right:rightSequence}}));
            wordPredictionCooldown = true;
            wordPredictionTimeout = setTimeout(() => {
              wordPredictionCooldown = false;
              wordPredictionTimeout = null;
            }, 2000);
          }
        }
      }
    } else {
      state.trail = [];
      if (shouldResetAfterHandLoss(false, wordHandsPresent)) {
        resetValidationAttempt();
        $("currentSign").textContent = "Show your hand";
        $("currentSign").classList.add("status");
        $("confFill").style.width = "0%";
        $("confText").textContent = "0%";
        wordHandsPresent = false;
      }
      $("currentSign").textContent = "Show your hand";
      $("currentSign").classList.add("status");
      $("confFill").style.width = "0%";
      $("confText").textContent = "0%";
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
