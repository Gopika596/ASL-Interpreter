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
    renderGuide,
    loadDatasetStatus,
    openDict,
    renderDict,
} from "./ui.js";
import { setMode, toggleMode } from "./translator.js";
import { updateSentenceUI, commit, loop } from "./translator.js";
import { speak } from "./speech.js";

const dictPanel = $("dictPanel");
const dictSearch = $("#dictSearch");
const dictClose = $("#dictClose");

async function init() {
    renderGuide();
    setMode("LETTERS");

    // Fetch server status (model mode, word vocab, thresholds)
    try {
        state.cfg = await (await fetch("/api/status")).json();
    } catch {
        state.cfg = null;
    }

    // Update word badge
    const wordBadge = $("#wordBadge");
    const wordSection = $("#wordSection");
    const wordList = $("#wordList");
    if (state.cfg && state.cfg.word_mode === "MODEL") {
        wordBadge.textContent = "WORDS: " + (state.cfg.words?.length || 0);
        wordBadge.className = "badge word-on";
        wordSection.style.display = "";
        wordList.innerHTML =
            (state.cfg.words || [])
                .map((w) => `<span class="chip">${w}</span>`).join("") +
            `<p class="hint">Perform a trained word sign; it is added to the sentence automatically.</p>`;
    } else {
        wordBadge.textContent = "WORDS: rules";
        wordBadge.className = "badge";
        wordList.innerHTML =
            `<p class="hint">Built-in motion + two-hand words are always active.
             Train the LSTM for more:
             <code>py main.py collect --word HELLO</code> &rarr;
             <code>py main.py train</code>.</p>`;
    }

    // Initialise MediaPipe HandLandmarker
    state.landmarker = await initLandmarker();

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