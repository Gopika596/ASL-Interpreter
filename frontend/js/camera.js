/**
 * Camera access and canvas sizing helpers.
 */
import { $, overlay, video } from "./state.js";

export const CAMERA_ATTEMPTS = [
    { video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false },
    { video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
    { video: true, audio: false },
];

export function sizeCanvas() {
    overlay.width = video.clientWidth || 1280;
    overlay.height = video.clientHeight || 720;
}

export async function startCamera() {
    // Some drivers/apps hold cams exclusively; progressively relax constraints.
    let lastErr;
    for (const constraints of CAMERA_ATTEMPTS) {
        try {
            return await navigator.mediaDevices.getUserMedia(constraints);
        } catch (e) {
            lastErr = e;
            if (e.name === "NotAllowedError") throw e; // permission denied: no point retrying
        }
    }
    throw lastErr;
}

export function showRetry(message) {
    const status = $("camStatus");
    status.style.display = "";
    status.innerHTML =
        `${message}<br><a href="#" onclick="location.reload()" ` +
        `style="color:#00e5ff">RETRY</a>`;
}

export function cameraErrorMessage(err) {
    if (err && (err.name === "NotAllowedError" || err.name === "SecurityError")) {
        return "Camera permission denied - allow camera in the address bar.";
    }
    if (err && (err.name === "NotReadableError" || err.name === "TrackStartError")) {
        return "Camera is held by another app. Close Zoom/Teams/Camera/duplicate tabs, then RETRY.";
    }
    return "Camera error: " + (err && err.message ? err.message : "unknown");
}
