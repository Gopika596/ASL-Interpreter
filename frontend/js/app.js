/**
 * ASL Translator - main entry point.
 *
 * Initialises MediaPipe, starts the camera, sets up event handlers,
 * and kicks off the detection loop.
 *
 * Run: open frontend/index.html in Chrome or Edge after starting the server
 *      (python -m app.main).
 */
import { $, state, video } from "./state.js";
import { initLandmarker } from "./hand_tracking.js";
import { startCamera, sizeCanvas, showRetry, cameraErrorMessage } from "./camera.js";
import {
    loadDatasetStatus,
    openDict,
    renderDict,
} from "./ui.js";
import { setMode, toggleMode } from "./translator.js";
import { updateSentenceUI, commit, loop } from "./translator.js";
import { speak } from "./speech.js";
import {loadStaticClassifier} from './static_classifier.js';
import {initHolistic} from './holistic_live.js';

const dictPanel = $("dictPanel");
const dictSearch = $("#dictSearch");
const dictClose = $("#dictClose");

async function init() {
    $("camStatus").textContent='Starting camera and recognition models…';
    setMode("LETTERS");

    // Fetch server status (model mode, word vocab, thresholds)
    try {
        state.cfg = await (await fetch("/api/status")).json();
    } catch {
        state.cfg = null;
    }

    // Update word badge
    const wordBadge = $("#wordBadge");
    wordBadge.textContent = state.cfg?.word_mode === 'MODEL' ? 'WORDS: ' + (state.cfg.words?.length || 0) : 'WORDS: rules';
    wordBadge.className = state.cfg?.word_mode === 'MODEL' ? 'badge word-on' : 'badge';

    // Initialise MediaPipe HandLandmarker
    state.landmarker = await initLandmarker();
    await loadStaticClassifier().catch(error=>console.warn('Static classifier unavailable',error));
    await initHolistic().catch(error=>console.warn('Holistic model unavailable',error));

    // Start camera
    const stream = await startCamera();
    video.srcObject = stream;
    // Wait for metadata to ensure video dimensions are known
    await new Promise((resolve, reject) => {
        video.onloadedmetadata = () => resolve();
        video.onerror = () => reject(video.error);
    });
    await video.play();
    sizeCanvas();
    window.addEventListener("resize", sizeCanvas);
    $("camStatus").style.display = "none";

    // Start the detection loop
    requestAnimationFrame(loop);
}

// --- Button event handlers --------------------------------------------------
$("btnSpace").onclick = () => {
    state.sentence += " ";
    updateSentenceUI();
};
$("btnBack").onclick = () => {
    state.sentence = state.sentence.slice(0, -1);
    updateSentenceUI();
};
$("btnClear").onclick = () => {
    state.sentence = "";
    updateSentenceUI();
};
$("btnSpeak").onclick = () => speak(state.sentence);
$("btnAuto").onclick = () => {
    state.autoSpeak = !state.autoSpeak;
    const e = $("#btnAuto");
    e.textContent = state.autoSpeak
        ? "\u{1F50A} Auto-speak: ON"
        : "\u{1F507} Auto-speak: OFF";
};
$("#btnMode").onclick = toggleMode;
$("#btnDict").onclick = openDict;
dictClose.onclick = () => $("#dictPanel").classList.remove("open");
dictSearch.addEventListener("input", renderDict);

// --- Keyboard shortcuts -----------------------------------------------------
window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "TEXTAREA") return;
    if (e.key === "Escape") {
        $("#dictPanel").classList.remove("open");
        return;
    }
    if (e.key === " ") {
        e.preventDefault();
        state.sentence += " ";
        updateSentenceUI();
    } else if (e.key === "Backspace") {
        e.preventDefault();
        state.sentence = state.sentence.slice(0, -1);
        updateSentenceUI();
    } else if (e.key === "Enter") {
        e.preventDefault();
        speak(state.sentence);
    } else if (e.key.toLowerCase() === "c") {
        e.preventDefault();
        state.sentence = "";
        updateSentenceUI();
    } else if (e.key.toLowerCase() === "t") {
        e.preventDefault();
        $("#btnAuto").click();
    } else if (e.key.toLowerCase() === "n") {
        e.preventDefault();
        toggleMode();
    }
});

// --- Start everything -------------------------------------------------------
init().catch((err) => {
    console.error(err);
    showRetry(cameraErrorMessage(err));
});
loadDatasetStatus();
setInterval(loadDatasetStatus, 15000);
