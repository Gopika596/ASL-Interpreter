/**
 * Shared application state, DOM helper, and configuration.
 *
 * All frontend modules import from this file to access common state
 * (sentence, mode, engine) and DOM references without circular imports.
 *
 * State is exposed as a mutable object so other modules can update it:
 *   import { state } from "./state.js";
 *   state.sentence = "HELLO";
 */
import { ASLEngine } from "./asl_engine.js";

// MediaPipe configuration
export const WASM_URL =
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
export const MODEL_URL =
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/" +
    "hand_landmarker/float16/1/hand_landmarker.task";

// DOM helper: accept either an element ID or a CSS selector.
export const $ = (id) =>
    id.startsWith("#") ? document.querySelector(id) : document.getElementById(id);

// Core DOM references
export const video = $("video");
export const overlay = $("overlay");
export const ctx = overlay.getContext("2d");

// --- Shared mutable state --------------------------------------------------
export const state = {
    landmarker: null,
    cfg: null,
    sentence: "",
    autoSpeak: false,
    signMode: "LETTERS",
    engine: new ASLEngine("LETTERS"),
    seqBuf: [],
    wordVotes: [],
    wordCooldown: 0,
    frameNo: 0,
    lastVideoTime: -1,
    frames: 0,
    fpsT: performance.now(),
    trail: [],
};

// EMA smoothing of landmarks
export const emaMap = new Map();
export const emaWorld = new Map();
export const EMA_A = 0.45;

export function emaSmooth(arr, map, key) {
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

// Hand skeleton connections
export const CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15],
    [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

export const HAND_COLORS = { Right: "#00e5ff", Left: "#ff2e88" };

