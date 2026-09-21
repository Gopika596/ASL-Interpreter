/**
 * WebSocket client for optional real-time server-side prediction.
 * Uses Socket.IO to connect to the backend.
 *
 * When a server-side model is available, the browser can stream
 * landmark frames over WebSocket and receive predictions with lower
 * latency than per-frame HTTP polling.
 */

const logger = console;

// Socket.IO client
let socket = null;
let reconnectTimer = null;
const WS_RECONNECT_MS = 5000;

// Flag to avoid overlapping word prediction requests
let wordPredictionPending = false;

/**
 * Connect to the WebSocket endpoint.
 * @param {function(label: string, confidence: number): void} onWordResult
 *   Callback invoked for each word prediction message from the server.
 * @param {function(label: string, confidence: number): void} onFrameResult
 *   Callback invoked for each frame prediction message from the server.
 */
export function connect(onWordResult, onFrameResult) {
  // Detect protocol: use https:// for wss, http:// for ws
  const proto = location.protocol === "https:" ? "https://" : "http://";
  const url = `${proto}${location.host}/ws/realtime`;

  socket = io(url, {
    transports: ["websocket"], // force websocket only
  });

  socket.on("connect", () => {
    logger.log("[ws] connected");
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
  });

  socket.on("disconnect", (reason) => {
    logger.log(`[ws] disconnected — ${reason}`);
    if (!reconnectTimer) {
      reconnectTimer = setTimeout(() => connect(onWordResult, onFrameResult), WS_RECONNECT_MS);
    }
  });

  socket.on("connect_error", (err) => {
    logger.error("[ws] connection error:", err);
    socket.disconnect();
  });

  // Handle word prediction response
  socket.on("prediction_word", (data) => {
    wordPredictionPending = false;
    if (onWordResult && data.label !== undefined) {
      onWordResult(data.label, data.confidence);
    }
  });

  // Handle frame prediction response (existing)
  socket.on("prediction", (data) => {
    if (onFrameResult && data.label !== undefined) {
      onFrameResult(data.label, data.confidence);
    }
  });

  // Handle errors
  socket.on("error", (err) => {
    logger.error("[ws] socket error:", err);
  });
}

/**
 * Send a single-frame landmark vector for prediction.
 * @param {Array<number>} landmarks - 21*3 = 63 numbers (x,y,z for each landmark)
 */
export function sendLandmarks(landmarks) {
  if (socket && socket.connected) {
    socket.emit("predict", { landmarks });
  }
}

/**
 * Send a two-hand 30-frame landmark sequence for V4 word prediction.
 * @param {{left: Array, right: Array}} sequences - each side is 30x21x3
 */
export function sendWordPrediction(sequences) {
  // Avoid overlapping requests
  if (wordPredictionPending || !socket || !socket.connected) {
    return;
  }
  wordPredictionPending = true;
  socket.emit("predict_word_v4", sequences);
}

/**
 * Disconnect from the WebSocket endpoint.
 */
export function disconnect() {
  if (socket) {
    socket.disconnect();
    socket = null;
  }
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  wordPredictionPending = false;
}