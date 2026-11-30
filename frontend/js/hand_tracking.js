/**
 * Hand tracking -- MediaPipe HandLandmarker initialisation, EMA smoothing,
 * and canvas drawing of hand skeletons.
 */
import { FilesetResolver, HandLandmarker } from
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

import {
    CONNECTIONS,
    HAND_COLORS,
    WASM_URL,
    MODEL_URL,
    ctx,
    emaMap,
    emaSmooth,
    overlay,
    video,
    state,
} from "./state.js";

/**
 * Initialise the MediaPipe HandLandmarker.
 * Returns the landmarker instance and stores it in shared state.
 */
export async function initLandmarker() {
    const visionSet = await FilesetResolver.forVisionTasks(WASM_URL);
    state.landmarker = await HandLandmarker.createFromOptions(visionSet, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.6,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
    });
    return state.landmarker;
}

/**
 * Run detection on the current video frame and return smoothed hands.
 */
export function detectHands(ts) {
    if (!state.landmarker || video.readyState < 2) return null;

    const res = state.landmarker.detectForVideo(video, ts);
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
                 res.handedness[i][0] &&
                 res.handedness[i][0].categoryName) || "Right",
        });
    }

    // A returning hand must not inherit the previous pose's smoothing history.
    const present = new Set(raw.map(h => h.handedness));
    for (const side of ['Left','Right']) if (!present.has(side)) {
        emaMap.delete(side); emaMap.delete(side + '_w');
    }
    // Smooth image coords (motion paths) and world coords (shape math)
    return raw.map((h) => ({
        handedness: h.handedness,
        rawLm: h.lm,
        rawWorld: h.wl,
        lm: emaSmooth(h.lm, emaMap, h.handedness),
        wl: h.wl ? emaSmooth(h.wl, emaMap, h.handedness + "_w") : null,
    }));
}

/**
 * Draw hand skeletons on the overlay canvas.
 */
export function drawHands(hands, liveByHand = {}) {
    if (!ctx) return;
    ctx.clearRect(0, 0, overlay.width, overlay.height);

    // Fading motion trail of the dominant hand's palm centre
    if (state.trail.length > 1) {
        ctx.lineWidth = 3;
        for (let i = 1; i < state.trail.length; i++) {
            ctx.strokeStyle =
                `rgba(255,200,87,${(i / state.trail.length * 0.8).toFixed(2)})`;
            ctx.beginPath();
            ctx.moveTo(state.trail[i - 1].x * overlay.width,
                       state.trail[i - 1].y * overlay.height);
            ctx.lineTo(state.trail[i].x * overlay.width,
                       state.trail[i].y * overlay.height);
            ctx.stroke();
        }
    }

    for (const h of hands) {
        const col = HAND_COLORS[h.handedness] || "#00e5ff";
        ctx.lineWidth = 3;
        ctx.strokeStyle = col;
        ctx.fillStyle = col;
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
        // Live reading beside the wrist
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

