/**
 * ASL Recognition Engine (client-side, zero-latency).
 *
 * Runs entirely in the browser on MediaPipe HandLandmarker output so there is
 * no server round-trip per frame. Pure math / no DOM -> importable in Node
 * for the fixture test-suite (scripts/test_asl_engine.mjs).
 *
 * Capabilities
 *   STATIC  one hand : A-Y (J/Z are motion), 0-9, I LOVE YOU, THUMBS UP
 *                      Distinguished twins: D vs 1 (middle-tip->thumb dist),
 *                      U vs V (gap), H vs V (orientation), S/T/M/N/A/E/O
 *                      (rotation-invariant palm-axis thumb zones), K/P/G/Q/L,
 *                      6/7/8/9 (per-finger pinches).
 *   MOTION  one hand : PLEASE (open-B circle CW), SORRY (fist circle CCW),
 *                      J (pinky J-hook), Z (index zig-zag), YES (fist nod),
 *                      HELLO / GOODBYE (shake by frame height),
 *                      NO (pinch tap), THANK YOU (flat-hand push-away).
 *   TWO-HANDS        : NAME (H hands tap), FRIEND (linked hooks, hold),
 *                      HELP (fist rises off flat palm).
 *
 * Coordinate system: MediaPipe normalized image coords.
 *   x -> right, y -> DOWN, z -> toward camera is NEGATIVE.
 */

// ----------------------------------------------------------------- indices
import {predictStatic, staticClassifierReady} from './static_classifier.js';
export const WRIST = 0;
export const T_CMC = 1, T_MCP = 2, T_IP = 3, T_TIP = 4;
export const I_MCP = 5, I_PIP = 6, I_DIP = 7, I_TIP = 8;
export const M_MCP = 9, M_PIP = 10, M_DIP = 11, M_TIP = 12;
export const R_MCP = 13, R_PIP = 14, R_DIP = 15, R_TIP = 16;
export const P_MCP = 17, P_PIP = 18, P_DIP = 19, P_TIP = 20;

const FINGERS = [
  [I_MCP, I_PIP, I_DIP, I_TIP],
  [M_MCP, M_PIP, M_DIP, M_TIP],
  [R_MCP, R_PIP, R_DIP, R_TIP],
  [P_MCP, P_PIP, P_DIP, P_TIP],
];

// ------------------------------------------------------------------ vec3
const vsub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vadd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const vmul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const vdot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vcross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const vlen = (a) => Math.hypot(a[0], a[1], a[2]);
const vdist = (a, b) => vlen(vsub(a, b));
function vnorm(a) {
  const l = vlen(a) || 1e-9;
  return [a[0] / l, a[1] / l, a[2] / l];
}

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
/** Angle cosine at joint b for segment a->b->j (1 = perfectly straight). */
function jointCosine(a, b, c) {
  const u = vnorm(vsub(b, a));
  const v = vnorm(vsub(c, b));
  return clamp(vdot(u, v), -1, 1);
}

// ------------------------------------------------------------- geometry
/**
 * Rotation-robust per-hand measurements.
 *
 * Lengths are in PALM UNITS (scaled by |wrist->middle_mcp|). Where meaningful
 * they are projected on the palm frame:
 *   ah : across the knuckle row  (index_mcp -> pinky_mcp, canonicalized)
 *   up : along the finger direction (wrist -> middle_mcp)
 *   nz : palm normal (used for rocking/shake detection)
 * Asymmetric image-x quantities are multiplied by sx (+1 Right, -1 Left) so a
 * mirrored selfie view behaves identically for either physical hand.
 */
export class HandGeom {
  /**
   * @param {Array<[number,number,number]>} lm21 raw landmarks
   * @param {string} handedness "Left" | "Right"
   */
  constructor(lm21, handedness) {
    const p = lm21.map((q) => [q[0], q[1], q[2]]);
    this.raw = p;
    this.handedness = handedness;
    this.sx = handedness === "Left" ? -1 : 1;

    const S = vdist(p[WRIST], p[M_MCP]) || 1e-6;
    this.S = S;

    // palm frame axes
    const ahRaw = vsub(p[P_MCP], p[I_MCP]);
    this.ahLen = Math.max(vlen(ahRaw) / S, 0.4);
    // Both vectors in the projection must use the SAME coordinate frame.
    // Reflecting only this axis inverted thumb zones for left hands.
    this.ah = vnorm(ahRaw);
    this.up = vnorm(vsub(p[M_MCP], p[WRIST]));
    this.nz = vcross(
      vnorm(vsub(p[I_MCP], p[WRIST])),
      vnorm(vsub(p[P_MCP], p[WRIST]))
    );

    // ---- per-finger state (self-normalised, works on real hands) ------
    // reach = straight-line MCP->TIP distance over the joint-chain length.
    // ~0.95-1.0 for a straight finger of ANY size/orientation (a real pinky
    // is only ~0.8x palm length yet reaches 0.95), ~0.3-0.6 when curled.
    this.reach = [];
    this.chain = [];
    this.straight = [];   // mean joint cosine: 1 straight .. -1 folded
    this.pipCos = [];     // angle at the PIP joint (1 = straight through)
    this.dipCos = [];     // angle at the DIP joint
    this.ext = [];        // confidently extended
    this.hooked = [];     // PIP straight + DIP folded (X / friend hooks)
    this.curled = [];     // folded toward palm
    this.tipRaise = [];   // tip height along palm-up, rel. its own MCP
    for (const [mcp, pip, dip, tip] of FINGERS) {
      const ch =
        (vdist(p[mcp], p[pip]) +
         vdist(p[pip], p[dip]) +
         vdist(p[dip], p[tip])) / S;
      const pc = jointCosine(p[mcp], p[pip], p[dip]);
      const dc = jointCosine(p[pip], p[dip], p[tip]);
      const sc = (pc + dc) / 2;
      const reach =
        (vdist(p[mcp], p[tip]) / S) / Math.max(ch, 1e-6);
      const raise = vdot(vsub(p[tip], p[mcp]), this.up) / S;
      this.chain.push(ch);
      this.reach.push(reach);
      this.straight.push(sc);
      this.pipCos.push(pc);
      this.dipCos.push(dc);
      // Allow a small natural bend, while retaining both length and joint gates.
      this.ext.push(reach > 0.86 && sc > 0.70);
      this.hooked.push(pc > 0.65 && dc < 0.78 && reach < 0.92);
      this.curled.push(sc < 0.42);
      this.tipRaise.push(raise);
    }

    // ---- thumb -------------------------------------------------------
    this.thumbStraight =
      jointCosine(p[T_CMC], p[T_IP], p[T_TIP]) > 0.82 ||
      jointCosine(p[T_MCP], p[T_IP], p[T_TIP]) > 0.88;
    this.pinch = FINGERS.map(([, , , tip]) => vdist(p[T_TIP], p[tip]) / S);
    // Clearance of the thumb tip from the knuckle-row SEGMENT (endpoints
    // clamped) -- robust for thumbs that extend past either end.
    const rowVec = vsub(p[P_MCP], p[I_MCP]);
    const rowLen2 = Math.max(vdot(rowVec, rowVec), 1e-9);
    const tt =
      clamp(vdot(vsub(p[T_TIP], p[I_MCP]), rowVec) / rowLen2, 0, 1);
    const rowPt = vadd(p[I_MCP], vmul(rowVec, tt));
    this.thumbClear = vdist(p[T_TIP], rowPt) / S;
    // Out = straight AND long from its own base AND clear of the knuckle
    // row. These tests keep wrapped-across fists (S/T/E/A) "not out".
    this.thumbOut =
      this.thumbStraight &&
      vdist(p[T_TIP], p[T_CMC]) / S > 0.62 &&
      this.thumbClear > 0.52;
    // thumb-tip position along the knuckle row: ~0 at index_mcp,
    // ~1 at pinky_mcp, negative outside on the thumb side.
    this.tProj =
      vdot(vsub(p[T_TIP], p[I_MCP]), this.ah) / S / this.ahLen;
    // thumb tip height along palm-up relative to index MCP knuckle row
    this.thumbRaise = vdot(vsub(p[T_TIP], p[I_MCP]), this.up) / S;

    // ---- finger direction (image space, canonicalized x) -------------
    const di = vsub(p[I_TIP], p[I_MCP]);
    this.dirIdx = vnorm([di[0] * this.sx, di[1], 0]);
    this.idxUp = -this.dirIdx[1];             // +1 fingers point up
    this.idxSide = Math.abs(this.dirIdx[0]);  // +1 fingers horizontal

    // ---- spreads & crossings -----------------------------------------
    this.gapIM = vdist(p[I_TIP], p[M_TIP]) / S;
    this.gapMR = vdist(p[M_TIP], p[R_TIP]) / S;
    this.gapRP = vdist(p[R_TIP], p[P_TIP]) / S;
    this.spreadAvg = (this.gapIM + this.gapMR + this.gapRP) / 3;
    this.crossedIM = vdot(vsub(p[M_TIP], p[I_TIP]),
                         vsub(p[M_MCP], p[I_MCP])) < 0 && this.gapIM < 0.42;

    this.extCount = this.ext.filter(Boolean).length;
  }

  /** Open-flat-B handshape (four fingers together, any thumb). */
  get isFlatB() {
    return this.extCount === 4 && this.spreadAvg < 0.40 && this.gapIM < 0.5;
  }
  get isOpenFive() {
    return this.extCount === 4 && this.thumbOut && this.spreadAvg >= 0.40;
  }
  get isFist() { return this.extCount === 0; }
  /**
   * Index clearly up while every other finger stays well below full
   * extension -- catches relaxed real-world "1"/D hands whose middle
   * finger is half-raised and flickers across the plain ext threshold.
   */
  get isIndexDominant() {
    return this.ext[0] &&
           Math.max(this.reach[1], this.reach[2], this.reach[3]) < 0.94;
  }
  get isIndexOnly() {
    return this.ext[0] && !this.ext[1] && !this.ext[2] && !this.ext[3];
  }
  get isPinkyOnly() {
    return this.ext[3] && !this.ext[0] && !this.ext[1] && !this.ext[2];
  }
  /** index+middle extended pair (U/V/H/K/R/2 family). */
  get isIMPair() {
    return this.ext[0] && this.ext[1] && !this.ext[2] && !this.ext[3];
  }
  /** Horizontal H-handshape (index+middle together, pointing sideways). */
  get isHShape() {
    return this.isIMPair && this.idxSide > 0.62 && this.gapIM < 0.32;
  }
  /** Curled index hook with a fist (X / FRIEND). */
  get isIndexHook() {
    return this.hooked[0] && this.extCount === 0;
  }
}

// ------------------------------------------------------------ static rules
/** A near-contact pinch must be distinct from every other fingertip. */
function isolatedPinch(g, finger) {
  return !g.ext[finger] && g.pinch[finger] < 0.38 &&
    g.pinch.every((distance, i) => i === finger || distance > g.pinch[finger] + 0.12);
}

/** Image-space thumb direction, canonicalized; returns its UP component. */
function thumbDirUp(g) {
  const p = g.raw;
  const d = vnorm([
    (p[T_TIP][0] - p[T_MCP][0]) * g.sx,
    p[T_TIP][1] - p[T_MCP][1],
    0,
  ]);
  return -d[1];
}

/**
 * Classify one hand.
 * @param {HandGeom} g measured hand
 * @param {"LETTERS"|"NUMBERS"} mode shared-shape disambiguation
 * @returns {{label:string, conf:number}|null}
 */
export function classifyStatic(g, mode = "LETTERS") {
  if (staticClassifierReady()) return g.classifierPoints ? predictStatic(g.classifierPoints,g.handedness,mode) : null;
  // gestures valid in both modes -------------------------------------
  if (g.extCount === 0 && g.thumbOut && g.thumbStraight) {
    if (thumbDirUp(g) > 0.50 && g.thumbRaise > 0.32) {
      return { label: "THUMBS UP", conf: 0.9 };
    }
  }
  return mode === "NUMBERS" ? numbersStatic(g) : lettersStatic(g);
}

export function lettersStatic(g) {
  const [ei, em, er, ep] = g.ext;
  const pin = g.pinch;
  const maxPinMRP = Math.max(pin[1], pin[2], pin[3]);

  // ---- distinctive multi-finger shapes ------------------------------
  if (ei && ep && !em && !er) return { label: "I LOVE YOU", conf: 0.92 };

  // F : index tip pinched against thumb, other three fingers up
  // (the index itself curls into the ring, so it is never "extended")
  if (em && er && ep && isolatedPinch(g, 0)) {
    return { label: "F", conf: clamp(1.1 - pin[0], 0.6, 0.96) };
  }
  // W : index+middle+ring spread, pinky down
  if (ei && em && er && !ep && g.gapIM > 0.22 && g.gapMR > 0.16) {
    return { label: "W", conf: 0.9 };
  }
  if (ei && em && er && !ep) return { label: "W", conf: 0.6 };

  // R : crossed index/middle
  if (g.isIMPair && g.crossedIM) return { label: "R", conf: 0.88 };

  // X : hooked index with the rest of the hand closed (runs before the
  // extension-count families because a hook is never "extended")
  if (g.hooked[0] && !g.ext[0] &&
      !g.ext[1] && !g.ext[2] && !g.ext[3]) {
    return { label: "X", conf: 0.86 };
  }

  // ---- two-finger family U V H K P ----------------------------------
  if (g.isIMPair) {
    // Both fingers already passed the length AND joint-angle extension gates.
    // Do not reinterpret a mildly bent pair as a one-finger sign.
    if (g.idxUp < -0.35) {
      // pointing down: K flipped = P (thumb wedged between)
      return g.thumbOut ? { label: "P", conf: 0.8 } : null;
    }
    if (g.idxSide > 0.78) {
      return g.gapIM < 0.36
        ? { label: "H", conf: 0.86 }
        : { label: "V", conf: 0.62 };
    }
    if (g.gapIM < 0.30) return { label: "U", conf: 0.9 };
    const between = g.thumbRaise > 0.10 && g.tProj > -0.05 && g.tProj < 0.55;
    if (g.thumbOut && between) return { label: "K", conf: 0.84 };
    return { label: "V", conf: g.gapIM > 0.42 ? 0.94 : 0.72 };
  }

  // ---- four fingers ---------------------------------------------------
  if (g.extCount === 4) {
    if (g.isOpenFive) return { label: "5", conf: 0.95 };
    return { label: "B", conf: g.spreadAvg < 0.30 ? 0.93 : 0.74 };
  }

  // ---- index-dominant family X G Q L D (vs bare "1") ------------------
  if (g.isIndexOnly || g.isIndexDominant) return indexFamily(g);

  // ---- pinky-only ----------------------------------------------------
  if (g.isPinkyOnly) {
    return g.thumbOut ? { label: "Y", conf: 0.9 } : { label: "I", conf: 0.9 };
  }

  // ---- fist + outstretched-but-horizontal thumb ------------------------
  // Low confidence on purpose: below the commit gate, so a casual fist
  // never silently types "A".
  if (g.extCount === 0 && g.thumbOut) return { label: "A", conf: 0.55 };

  const out = closedHandStatic(g);
  return out;
}

/**
 * Index-dominant family: X G Q L D -- and the bare numeral-one shape,
 * which deliberately reads as NOTHING in LETTERS mode (only NUMBERS
 * mode maps it to 1).
 */
export function indexFamily(g) {
  if (g.hooked[0]) return { label: "X", conf: 0.85 };
  const tUp = thumbDirUp(g);
  if (g.thumbOut) {
    if (g.idxUp < -0.35) return { label: "Q", conf: 0.82 };
    if (g.idxSide > 0.78) {
      // G : index points sideways, thumb lying parallel above it
      return tUp > -0.50 ? { label: "G", conf: 0.85 } : null;
    }
    // L : right angle between upright index and outstretched thumb
    return { label: "L", conf: Math.abs(tUp) < 0.72 ? 0.9 : 0.62 };
  }
  if (g.idxUp > 0.2) {
    // *** THE D / 1 DISCRIMINATOR ***
    // D : middle/ring/pinky curl forward and ARCH UP so the middle tip
    //     reaches the raised thumb (small middle pinch, tip at/above
    //     knuckle level). Bare "1": those fingers fold FLAT INTO the
    //     palm, dropping the middle tip well below its knuckle.
    if (g.pinch[1] < 0.85 && g.tipRaise[1] > -0.15) {
      return { label: "D", conf: 0.9 };
    }
    // Bare numeral ONE: neighbours folded FLAT INTO the palm (tips below
    // their knuckles). No ASL letter collides with this exact shape, so
    // it safely reads as "1" even in LETTERS mode.
    if (g.reach[1] < 0.94 && g.tipRaise[1] < -0.10 &&
        g.curled[1] && g.curled[2]) {
      return { label: "1", conf: 0.85 };
    }
    return null;
  }
  return null;
}


/**
 * Closed-hand family O C E S T N M A.
 * Uses the rotation-invariant palm-axis thumb projection (tProj) instead of
 * raw image x-coordinates, so tilting the hand no longer breaks M/N/T/S/A.
 */
export function closedHandStatic(g) {
  const pin = g.pinch;
  const maxPinMRP = Math.max(pin[1], pin[2], pin[3]);
  const tipsUp = g.tipRaise.filter((r) => r > 0.10).length;
  const tipsLow = g.tipRaise.filter((r) => r < 0.05).length;
  const tp = g.tProj;   // 0 at index knuckle .. 1 at pinky knuckle
  const tr = g.thumbRaise;

  // O : all fingertips curve around to the thumb, tips stay above knuckles
  if (maxPinMRP < 0.60 && pin[0] < 0.70 && tipsUp >= 2) {
    // A matched O must not be made uncommittable by an unrelated distance score.
    return { label: "O", conf: clamp(1.05 - maxPinMRP, 0.72, 0.92) };
  }
  // E : fingertips folded DOWN against the palm, thumb resting centrally
  // over them (low, near the index half -- an S crosses further across)
  if (tipsLow >= 3 && maxPinMRP < 1.10 && pin[0] < 1.05 &&
      tr < -0.02 && tp < 0.35) {
    return { label: "E", conf: 0.85 };
  }
  // C : wide thumb-index aperture, everything curved
  if (pin[0] >= 0.45 && pin[0] <= 1.40 && maxPinMRP > 0.70 && tipsUp >= 1) {
    return { label: "C", conf: clamp(pin[0] / 1.3, 0.72, 0.9) };
  }
  // T / N / M : thumb tip tucked INTO a gap between the knuckles.
  // Bands are measured along the knuckle-row axis (tp) with a height
  // window (tr) so a thumb merely lying ACROSS the fist (S) never lands
  // in a gap band, and an A (beside/outside) reads negative tp.
  const inBand = (lo, hi, trLo, trHi) =>
    tp >= lo && tp <= hi && tr >= trLo && tr <= trHi;
  if (inBand(-0.02, 0.22, -0.05, 0.60)) {
    return { label: "T", conf: 0.82 };
  }
  if (inBand(0.22, 0.48, -0.20, 0.40)) {
    return { label: "N", conf: 0.82 };
  }
  if (inBand(0.48, 0.88, -0.20, 0.35)) {
    return { label: "M", conf: 0.8 };
  }
  // S : thumb laid ACROSS the curled fingers, low over the tips
  if (tp > 0.15 && tr < 0.15) return { label: "S", conf: 0.82 };
  // A : thumb clearly BESIDE / outside the fist on the index side.
  // Anything ambiguous returns null -- an unknown pose must never be
  // guessed into a letter (that is how wrong letters got typed before).
  if (tp < -0.05) return { label: "A", conf: 0.88 };
  return null;
}

// ------------------------------------------------------------ motion math
/**
 * Signed cumulative turning of an orbit around its own centroid.
 * Positive sum = counter-clockwise on screen (y-up convention).
 * @returns {{sum:number, radius:number}}
 */
export function orbitAnalysis(pts) {
  if (pts.length < 8) return { sum: 0, radius: 0 };
  let cx = 0, cy = 0;
  for (const q of pts) { cx += q.x; cy += q.y; }
  cx /= pts.length; cy /= pts.length;
  let sum = 0, radius = 0, prev = null;
  for (const q of pts) {
    const a = Math.atan2(-(q.y - cy), q.x - cx); // y-up angle
    radius += Math.hypot(q.x - cx, q.y - cy);
    if (prev !== null) {
      let d = a - prev;
      while (d > Math.PI) d -= 2 * Math.PI;
      while (d < -Math.PI) d += 2 * Math.PI;
      sum += d;
    }
    prev = a;
  }
  return { sum, radius: radius / pts.length };
}

/**
 * Split a 2-D path into straight segments by clustering consecutive
 * direction samples; runs shorter than minSeg (corner-transition noise)
 * are discarded.
 * @param {Array<{x:number,y:number}>} pts
 * @param {number} k lookback spacing (frames)
 * @param {number} minSeg minimum emitted segment length (normalized units)
 * @returns {Array<{dx:number,dy:number,len:number}>}
 */
export function segments(pts, k = 4, minSeg = 0.045) {
  const dirs = [];
  for (let i = k; i < pts.length; i++) {
    const dx = pts[i].x - pts[i - k].x;
    const dy = pts[i].y - pts[i - k].y;
    const l = Math.hypot(dx, dy);
    if (l >= minSeg * 0.7) dirs.push({ dx, dy, l });
  }
  const runs = [];
  let cur = null;
  for (const d of dirs) {
    if (!cur) { cur = { dx: d.dx, dy: d.dy }; continue; }
    const dot = clamp(
      (cur.dx * d.dx + cur.dy * d.dy) /
      (Math.hypot(cur.dx, cur.dy) * d.l), -1, 1);
    if (Math.acos(dot) > 0.61) {          // ~35 deg corner -> new run
      runs.push(cur); cur = { dx: d.dx, dy: d.dy };
    } else {
      cur.dx += d.dx; cur.dy += d.dy;
    }
  }
  if (cur) runs.push(cur);
  return runs
    .map((s) => ({ dx: s.dx, dy: s.dy, len: Math.hypot(s.dx, s.dy) }))
    .filter((s) => s.len >= minSeg);
}

/** Z : horizontal / diagonal-down / horizontal (mirrored for left hand). */
export function looksLikeZ(segs, sx = 1) {
  if (segs.length !== 3) return false;
  const [a, b, c] = segs;
  const sgn = (v) => Math.sign(v * sx);
  const hor = (s) => Math.abs(s.dx) > Math.abs(s.dy) * 1.15;
  const diagDown = (s) =>
    s.dy > 0 && Math.abs(s.dy) > Math.abs(s.dx) * 0.55;
  return (
    segs[0].len > 0.045 && segs[1].len > 0.055 && segs[2].len > 0.045 &&
    hor(a) && diagDown(b) && hor(c) &&
    sgn(a.dx) !== 0 && sgn(a.dx) === sgn(c.dx) && sgn(a.dx) === -sgn(b.dx)
  );
}

/**
 * J : strong vertical stroke then a terminal horizontal hook that curls
 * back against the initial drift (canonicalized by handedness).
 */
export function looksLikeJ(segs, sx = 1) {
  if (segs.length < 1 || segs.length > 3) return false;
  const drop = segs.reduce((acc, s) => acc + s.dy, 0);
  if (drop < 0.085) return false;
  const last = segs[segs.length - 1];
  const first = segs[0];
  const hookBig =
    Math.abs(last.dx * sx) > 0.05 &&
    Math.abs(last.dy) < Math.abs(last.dx) * 1.5;
  if (!hookBig) return false;
  if (segs.length === 1) return true; // one smooth curved stroke
  const drift = first.dx * sx;
  // Small drift happens naturally (the stroke curves into the hook); only
  // reject when the stroke clearly travelled AWAY from the hook side.
  return Math.abs(drift) < 0.08 ||
         Math.sign(last.dx * sx) !== Math.sign(drift);
}

/** Zero-crossing count of a detrended scalar series above an amplitude. */
export function oscillations(vals, minAmp = 0.018) {
  if (vals.length < 5) return 0;
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const d = vals.map((v) => v - mean);
  const peak = Math.max(...d.map(Math.abs));
  if (peak < minAmp) return 0;
  let cross = 0;
  for (let i = 1; i < d.length; i++) {
    if (d[i - 1] <= 0 && d[i] > 0) cross++;
    else if (d[i - 1] >= 0 && d[i] < 0) cross++;
  }
  return peak >= minAmp ? cross : 0;
}

/** Count completed low<->high excursions across a band (tap detector). */
export function bandCycles(vals, lo = 0.26, hi = 0.46) {
  let cycles = 0, state = null;
  for (const v of vals) {
    if (state !== "low" && v < lo) { state = "low"; }
    else if (state === "low" && v > hi) { state = "high"; cycles++; }
  }
  return cycles;
}

/** Digits 0-9 (one-handed ASL counting). */
export function numbersStatic(g) {
  const [ei, em, er, ep] = g.ext;
  const pin = g.pinch;
  const maxPinMRP = Math.max(pin[1], pin[2], pin[3]);
  const tipsUp = g.tipRaise.filter((r) => r > 0.08).length;

  // 0 : O-shaped ring
  if (maxPinMRP < 0.58 && pin[0] < 0.68 && tipsUp >= 2) {
    return { label: "0", conf: 0.9 };
  }
  // 9..6 : one fingertip pinched to the thumb, the OTHER THREE extended
  // (the pinching finger itself is curled into the ring, never "extended")
  if (em && er && ep && isolatedPinch(g, 0)) return { label: "9", conf: 0.95 };
  if (ei && er && ep && isolatedPinch(g, 1)) return { label: "8", conf: 0.92 };
  if (ei && em && ep && isolatedPinch(g, 2)) return { label: "7", conf: 0.92 };
  if (ei && em && er && isolatedPinch(g, 3)) return { label: "6", conf: 0.92 };

  if (g.extCount === 4) {
    return g.thumbOut
      ? { label: "5", conf: 0.95 }
      : { label: "4", conf: g.spreadAvg > 0.25 ? 0.9 : 0.72 };
  }
  // 3 : thumb + index + middle
  if (ei && em && !er && !ep && g.thumbOut) return { label: "3", conf: 0.9 };
  // 1 : index clearly up while every neighbour stays clearly below full
  //     extension -- relaxed real hands flicker the middle finger across
  //     the plain ext threshold, dominance handles them.
  // 2 : index+middle BOTH fully extended, spread upright
  if (g.isIMPair) {
    if (g.idxSide > 0.78 || g.idxUp < -0.35) return null; // H/P are not 2
    return { label: "2", conf: g.gapIM >= 0.28 ? 0.92 : 0.55 };
  }
  // Evaluate the distinct two-finger family BEFORE relaxed index dominance.
  if (g.isIndexDominant && g.idxUp > 0.15) return { label: "1", conf: 0.88 };
  // 1 : index up, rest folded any way (this is exactly why D reads as 1 here)
  if (g.isIndexOnly && g.idxUp > 0.15) return { label: "1", conf: 0.9 };
  return null;
}

// ------------------------------------------------------------ motion engine
const WIN_MS = 2300;            // rolling path window
const REFRACTORY_MS = 1700;     // per-label motion refractory

function shapeTags(g) {
  // Motion gates are deliberately looser than the static classifier:
  // a relaxed real fist with a semi-out thumb is still a "fist" for
  // circling, a slightly spread open hand is still "flat" for waves.
  return {
    fist: g.extCount === 0,
    flat: g.extCount === 4 && g.spreadAvg < 0.52,
    open: g.extCount === 4,
    pinky: g.isPinkyOnly,
    idx: g.isIndexOnly && !g.hooked[0],
    imp: g.isIMPair,
    hook: g.isIndexHook,
  };
}

function median(arr) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

/**
 * Rolling-window motion recogniser. Each hand keeps an independent path
 * buffer; detectors run only when the gating handshape was stable for most
 * of the window, so ordinary letter poses never trigger word signs.
 */
export class MotionEngine {
  static MAXLEN = 80;

  constructor() {
    this.bufs = new Map();
    this.refractory = new Map();
    this.suppress = new Set();
    this.status = { kind: null, pct: 0 };
    this.point = null;   // tracked fingertip for the HUD trail
    this.moving = false; // dominant hand travelling? (static-commit gate)
    this.slots = [];     // stable per-hand identities across frames
    this.slotSeq = 0;
    this.pairZone = false; // two hands engaged -> single-hand letters mute
    this.lockUntil = 0;    // global motion cooldown after any emit
    this.pairBuf = [];     // identity-free two-hand telemetry
    this._lastCountKey = null;
    this._lastPairZone = false;
    this.resetStatics = false;
  }

  _buf(key) {
    if (!this.bufs.has(key)) this.bufs.set(key, []);
    return this.bufs.get(key);
  }
  _muted(label, ts) { return ts < (this.refractory.get(label) || 0); }

  _emit(label, ts, events, clearKeys = []) {
    if (this._muted(label, ts)) return false;
    this.refractory.set(label, ts + REFRACTORY_MS);
    this.lockUntil = ts + 700;   // global cooldown: no chain-fires
    events.push(label);
    for (const k of clearKeys) this.bufs.set(k, []);
    this.status = { kind: null, pct: 0 };
    return true;
  }

  _path(entries, prop) {
    return entries.map((e) => ({ x: e[prop + "x"], y: e[prop + "y"] }));
  }
  _pathLen(entries, prop) {
    let L = 0;
    for (let i = 1; i < entries.length; i++) {
      L += Math.hypot(entries[i][prop + "x"] - entries[i - 1][prop + "x"],
                      entries[i][prop + "y"] - entries[i - 1][prop + "y"]);
    }
    return L;
  }

  /**
   * Feed one frame.
   *
   * Buffers are keyed "Solo" when exactly one hand is visible: MediaPipe's
   * Left/Right label flickers while a hand rotates, which used to split one
   * hand's path across two buffers and killed every motion detector.
   *
   * @param {number} ts monotonic ms
   * @param {Array<HandGeom>} hands
   * @returns {{events:string[], suppress:Set<string>}}
   */
  update(ts, hands, mode = "WORDS") {
    const events = [];
    this.suppress = new Set();
    this.status = { kind: null, pct: 0 };

    // ---- stable slot tracking ----------------------------------------
    // Greedy nearest-slot assignment with UNIQUE pairing: two detections
    // in the same frame are two physical hands and can NEVER merge into
    // one slot -- even when the hands touch (that was the collapse).
    // This survives Left/Right label swaps and overlapping hands.
    const MATCH_MAX = 0.18; // max palm travel between frames (normalized)
    const dets = hands.map((g) => {
      const cx = (g.raw[WRIST][0] + g.raw[M_MCP][0]) / 2;
      const cy = (g.raw[WRIST][1] + g.raw[M_MCP][1]) / 2;
      return { g, cx, cy };
    });
    const cand = [];
    dets.forEach((d, hi) => {
      this.slots.forEach((s, si) => {
        const dist = Math.hypot(s.x - d.cx, s.y - d.cy);
        if (dist <= MATCH_MAX) cand.push({ hi, si, dist });
      });
    });
    cand.sort((a, b) => a.dist - b.dist);
    const hUsed = new Set(), sUsed = new Set();
    const keyOf = new Array(dets.length).fill(null);
    for (const c of cand) {
      if (hUsed.has(c.hi) || sUsed.has(c.si)) continue;
      hUsed.add(c.hi);
      sUsed.add(c.si);
      this.slots[c.si].x = dets[c.hi].cx;
      this.slots[c.si].y = dets[c.hi].cy;
      keyOf[c.hi] = this.slots[c.si].id;
    }
    dets.forEach((d, hi) => {
      if (!keyOf[hi]) {
        const s = { id: "S" + this.slotSeq++, x: d.cx, y: d.cy };
        this.slots.push(s);
        keyOf[hi] = s.id;
      }
    });
    const entries = dets.map((d, hi) => ({ geom: d.g, key: keyOf[hi] }));
    const seenIds = new Set(keyOf);
    this.slots = this.slots.filter((s) => seenIds.has(s.id));

    // Interaction zone: two hands within touching range means a two-hand
    // sign is forming -- single-hand letters must stay completely silent
    // (this was the source of random letters during NAME/FRIEND/HELP).
    this.pairZone = false;
    if (entries.length === 2) {
      const ga = entries[0].geom, gb = entries[1].geom;
      const savg = (ga.S + gb.S) / 2;
      const gap = Math.hypot(
        ga.raw[WRIST][0] - gb.raw[WRIST][0],
        ga.raw[WRIST][1] - gb.raw[WRIST][1]);
      if (mode === "WORDS" && gap < 4.6 * savg) this.pairZone = true;
    }

    // ---- reset-on-transition -----------------------------------------
    // Whenever the visible hand COUNT changes (1<->2) or an interaction
    // zone closes, wipe all per-hand history. Buffers containing frames
    // from before a merge/separation produced phantom words afterwards --
    // mixed histories are now structurally impossible.
    const countKey = "n" + hands.length;
    this.resetStatics =
      this._lastCountKey !== countKey ||
      (this._lastPairZone && !this.pairZone);
    if (this.resetStatics) {
      this.bufs.clear();
      this.pairBuf.length = 0;
    }
    this._lastCountKey = countKey;
    this._lastPairZone = this.pairZone;

    for (const en of entries) {
      const g = en.geom;
      const buf = this._buf(en.key);
      buf.push({
        t: ts,
        wx: g.raw[WRIST][0], wy: g.raw[WRIST][1], z: g.raw[WRIST][2],
        ix: g.raw[I_TIP][0], iy: g.raw[I_TIP][1],
        mx: g.raw[M_TIP][0], my: g.raw[M_TIP][1],
        px: g.raw[P_TIP][0], py: g.raw[P_TIP][1],
        s: g.S, pinI: g.pinch[0], sx: g.sx,
        shape: shapeTags(g),
      });
      while (buf.length > MotionEngine.MAXLEN ||
             (buf.length > 2 && ts - buf[0].t > WIN_MS)) buf.shift();
    }

    // ---- identity-free PAIR telemetry ---------------------------------
    // Two-hand signs are measured with metrics that do NOT depend on
    // which hand is which (tip-gap ratios, pose combos, centroid). That
    // makes them immune to the identity swaps that happen whenever two
    // hands touch -- the #1 live killer of NAME/FRIEND/HELP.
    if (hands.length === 2) {
      const ga = entries[0].geom, gb = entries[1].geom;
      const savg = (ga.S + gb.S) / 2;
      const shA = shapeTags(ga), shB = shapeTags(gb);
      const gI = Math.hypot(ga.raw[I_TIP][0] - gb.raw[I_TIP][0],
                            ga.raw[I_TIP][1] - gb.raw[I_TIP][1]) / savg;
      const gM = Math.hypot(ga.raw[M_TIP][0] - gb.raw[M_TIP][0],
                            ga.raw[M_TIP][1] - gb.raw[M_TIP][1]) / savg;
      const tipGap = Math.min(gI, gM);
      this.pairBuf.push({
        t: ts,
        tipGap,
        wrGap: Math.hypot(ga.raw[WRIST][0] - gb.raw[WRIST][0],
                          ga.raw[WRIST][1] - gb.raw[WRIST][1]) / savg,
        cy: (ga.raw[WRIST][1] + gb.raw[WRIST][1]) / 2,
        helpPose: (shA.fist && (shB.flat || shB.open)) ||
                  (shB.fist && (shA.flat || shA.open)),
        namePose: shA.imp && shB.imp,
        friendPose: shA.hook && shB.hook,
      });
      while (this.pairBuf.length > 60 ||
             (this.pairBuf.length > 2 &&
              ts - this.pairBuf[0].t > WIN_MS)) this.pairBuf.shift();
    } else {
      this.pairBuf.length = 0;
    }

    // Global motion cooldown: after ANY word fires, no other motion word
    // may fire for a short time (prevents chain-fires like SORRY->YES).
    const locked = ts < this.lockUntil;

    if (entries.length && !locked && !this.pairZone && mode !== "NUMBERS") {
      const dom = entries.slice().sort((a, b) => b.geom.S - a.geom.S)[0];
      events.push(...this._single(ts, dom.key, dom.geom.sx, mode));
    }
    if (mode === "WORDS" && entries.length === 2 && !locked &&
        entries[0].key !== entries[1].key) {
      // Pair words live INSIDE the interaction zone -- the zone only
      // mutes single-hand letters below.
      events.push(...this._pair(ts));
    }

    // Velocity flag: a hand that is travelling should never commit static
    // letters ("prints blindly without waiting").
    this.moving = false;
    if (entries.length) {
      const domKey =
        entries.slice().sort((a, b) => b.geom.S - a.geom.S)[0].key;
      const db = this._buf(domKey);
      if (db.length >= 5) {
        this.moving = this._pathLen(db.slice(-5), "w") > 0.02;
      }
    }

    // While a gated motion builds, hold back the static labels that share
    // its handshape (drawing a J must not type "I" first).
    for (const en of entries) {
      const buf = this._buf(en.key).slice(-14);
      if (buf.length < 8 || this._pathLen(buf, "w") < 0.014) continue;
      const frac = (k) =>
        buf.filter((e) => e.shape[k]).length / buf.length;
      if (mode === "NUMBERS") continue;
      if (frac("pinky") > 0.7)
        ["I", "Y"].forEach((l) => this.suppress.add(l));
      else if (frac("idx") > 0.7)
        ["D", "X"].forEach((l) => this.suppress.add(l));
      else if (mode !== "WORDS") continue;
      else if (frac("flat") > 0.7 || frac("open") > 0.7)
        ["B", "4", "5"].forEach((l) => this.suppress.add(l));
      else if (frac("fist") > 0.7)
        ["A", "S", "E", "T", "M", "N"].forEach((l) => this.suppress.add(l));
      else if (frac("imp") > 0.7)
        ["U", "V", "H", "R", "K", "P", "2"]
          .forEach((l) => this.suppress.add(l));
    }
    return { events, suppress: this.suppress, resetStatics: this.resetStatics };
  }

  /** Path-sampling spacing matched to the camera's real frame interval. */
  _k(buf) {
    if (buf.length < 4) return 4;
    const span = Math.min(8, buf.length - 1);
    const dt = (buf[buf.length - 1].t -
                buf[buf.length - 1 - span].t) / span;
    return clamp(Math.round(150 / Math.max(dt, 16)), 3, 8);
  }

  /**
   * Trailing sub-window that actually contains `minLen` of travel.
   * Detectors must measure durations over the MOVEMENT only -- idle time
   * held before a stroke used to blow every duration limit.
   */
  _activeWindow(entries, minLen, prop = "w") {
    let acc = 0;
    let i = entries.length - 1;
    while (i > 0 && acc < minLen) {
      acc += Math.hypot(
        entries[i][prop + "x"] - entries[i - 1][prop + "x"],
        entries[i][prop + "y"] - entries[i - 1][prop + "y"]);
      i--;
    }
    const win = entries.slice(Math.max(0, i));
    return win.length >= 8 ? win : entries.slice(-Math.min(entries.length, 8));
  }

  /** Single-hand motion detectors (dominant hand's buffer). */
  _single(ts, key, sxIn = 1, mode = "WORDS") {
    const bufAll = this._buf(key);
    if (bufAll.length < 8) return [];
    const events = [];
    const recent = bufAll.slice(-60);
    const frac = (k) =>
      recent.filter((e) => e.shape[k]).length / recent.length;
    const sx = sxIn || 1;
    const recentDur = recent[recent.length - 1].t - recent[0].t;
    const dbg = (...a) => {
      if (globalThis.ASL_DEBUG ||
          (typeof process !== "undefined" && process.env &&
           process.env.ASL_DEBUG)) {
        console.log("[motion]", ...a);
      }
    };

    // HUD trail follows the FINGER performing the motion, not the palm:
    // a J is drawn by the pinky tip, a Z by the index tip.
    const lastPt = recent[recent.length - 1];
    if (frac("pinky") > 0.55) {
      this.point = { x: lastPt.px, y: lastPt.py };
    } else if (frac("idx") > 0.55) {
      this.point = { x: lastPt.ix, y: lastPt.iy };
    } else {
      this.point = { x: lastPt.wx, y: lastPt.wy };
    }

    // What the engine currently sees -- surfaced to the HUD so users can
    // tell exactly which handshape is being interpreted.
    this.shapeName =
      frac("pinky") > 0.55 ? "pinky up" :
      frac("idx")   > 0.55 ? "index out" :
      frac("imp")   > 0.55 ? "two fingers" :
      frac("open")  > 0.55 ? "open palm" :
      frac("flat")  > 0.55 ? "flat palm" :
      frac("fist")  > 0.55 ? "fist" :
      frac("hook")  > 0.55 ? "hooked index" : "";

    // Durations are measured over the ACTIVE travel time (idle holding
    // cannot inflate them), while SHAPE analysis always sees the full
    // window -- truncating would destroy multi-leg/cumulative patterns.
    const actW = this._activeWindow(recent, 0.10, "w");
    const wActDur = actW[actW.length - 1].t - actW[0].t;

    // THANK-YOU candidacy: the hand must START in the CHIN band and push
    // outward/downward -- a forehead pose is explicitly rejected.
    let tyStrong = false;
    if (frac("flat") > 0.7) {
      const n0 = Math.max(3, Math.floor(actW.length * 0.25));
      const tFirst = actW.slice(0, n0);
      const tLast = actW.slice(-n0);
      const medS = median(tFirst.map((e) => e.s));
      const maxS = Math.max(...actW.map((e) => e.s));
      const zDrop = median(tFirst.map((e) => e.z)) -
                    actW[actW.length - 1].z;
      const startCy = tFirst.reduce((a, e) => a + e.wy, 0) / n0;
      const endCy = tLast.reduce((a, e) => a + e.wy, 0) / n0;
      const chinBand = startCy >= 0.44 && startCy <= 0.74;
      const driftsOut = maxS > medS * 1.10 || zDrop > 0.032;
      const driftsDown = endCy - startCy > 0.012 || maxS > medS * 1.16;
      tyStrong = chinBand && driftsOut && driftsDown;
      dbg(key, "TY cand", "startCy", startCy.toFixed(2),
          "endCy", endCy.toFixed(2), "grow",
          (maxS / (medS || 1)).toFixed(2), "strong", tyStrong);
    }

    // circle on chest: open/flat palm or fist orbiting its own centroid.
    // Requires a CLOSED LOOP (net displacement small vs total travel) so a
    // forward push can never register as an orbit.
    if (mode === "WORDS" && (frac("flat") > 0.6 || frac("open") > 0.6 || frac("fist") > 0.6) &&
        wActDur >= 300 && wActDur <= 2600 && !tyStrong) {
      const pth = this._path(recent, "w");
      let plen = 0;
      for (let i = 1; i < pth.length; i++) {
        plen += Math.hypot(pth[i].x - pth[i - 1].x,
                           pth[i].y - pth[i - 1].y);
      }
      const net = Math.hypot(pth[pth.length - 1].x - pth[0].x,
                             pth[pth.length - 1].y - pth[0].y);
      const closedLoop = net < 0.45 * Math.max(plen, 1e-6);
      const orb = orbitAnalysis(pth);
      dbg(key, "circle gates", frac("flat").toFixed(2), frac("open").toFixed(2),
          frac("fist").toFixed(2), "dur", wActDur | 0,
          "sum", orb.sum.toFixed(2), "r", orb.radius.toFixed(3),
          "closed", closedLoop);
      if (orb.radius > 0.032 && Math.abs(orb.sum) >= 5.0 && closedLoop) {
        // orbitAnalysis is y-up: negative sum = clockwise on screen
        if (this._emit(orb.sum < 0 ? "PLEASE" : "SORRY", ts, events, [key])) {
          return events;
        }
      } else if (orb.radius > 0.018) {
        this.status = {
          kind: "circle",
          pct: clamp(Math.abs(orb.sum) / 4.8, 0, 0.98),
          dir: orb.sum < 0 ? "clockwise" : "counter-clockwise",
        };
      }
    }
    // Z : index finger zig-zag
    if (frac("idx") > 0.55) {
      const actI = this._activeWindow(recent, 0.13, "i");
      const iDur = actI[actI.length - 1].t - actI[0].t;
      const segs = segments(this._path(recent, "i"), this._k(bufAll), 0.038);
      dbg(key, "Z", frac("idx").toFixed(2), "dur", iDur | 0,
          JSON.stringify(segs));
      if (iDur <= 2600 &&
          looksLikeZ(segs, sx) && this._emit("Z", ts, events, [key])) {
        return events;
      }
    }
    // J : pinky stroke + hook
    if (frac("pinky") > 0.55) {
      const actP = this._activeWindow(recent, 0.12, "p");
      const pDur = actP[actP.length - 1].t - actP[0].t;
      const segs = segments(this._path(recent, "p"), this._k(bufAll), 0.038);
      dbg(key, "J", frac("pinky").toFixed(2), "dur", pDur | 0,
          JSON.stringify(segs));
      if (pDur <= 2400 &&
          looksLikeJ(segs, sx) && this._emit("J", ts, events, [key])) {
        return events;
      }
    }
    if (mode !== "WORDS") return events;

    // YES : fist nodding up-down
    if (frac("fist") > 0.7) {
      const actNod = this._activeWindow(recent, 0.07, "w");
      const nDur = actNod[actNod.length - 1].t - actNod[0].t;
      const osc = oscillations(recent.map((e) => e.wy), 0.012);
      dbg(key, "YES", frac("fist").toFixed(2), "osc", osc, "dur", nDur | 0);
      if (nDur >= 280 && nDur <= 2000 &&
          osc >= 3 && this._emit("YES", ts, events, [key])) {
        return events;
      }
    }
    // GOODBYE (finger-flap): the palm stays put while the four fingers
    // open and close -- the most natural way people wave goodbye.
    if ((frac("flat") > 0.6 || frac("open") > 0.6)) {
      const wristStill = this._pathLen(recent.slice(-10), "w") < 0.05;
      const flap = oscillations(recent.map((e) => e.my), 0.028);
      dbg(key, "flap", "still", wristStill, "osc", flap,
          "dur", recentDur | 0);
      if (wristStill && recentDur >= 500 && flap >= 3 &&
          this._emit("GOODBYE", ts, events, [key])) {
        return events;
      }
    }
    // HELLO / GOODBYE : deliberate flat-hand side shake. Strict on
    // purpose -- 4 crossings at clear amplitude AND laterally-dominant
    // travel, so casual hand movement can never fire it.
    if ((frac("flat") > 0.6 || frac("open") > 0.6) && !tyStrong) {
      const shk = this._activeWindow(recent, 0.16, "w");
      const sAct = shk[shk.length - 1].t - shk[0].t;
      const sFull = recent[recent.length - 1].t - recent[0].t;
      let tX = 0, tY = 0;
      for (let i = 1; i < shk.length; i++) {
        tX += Math.abs(shk[i].wx - shk[i - 1].wx);
        tY += Math.abs(shk[i].wy - shk[i - 1].wy);
      }
      const oscX = oscillations(recent.map((e) => e.wx), 0.024);
      const lateral = tX > tY * 1.3;
      dbg(key, "shake", "osc", oscX, "dur", sFull | 0,
          "act", sAct | 0, "tX", tX.toFixed(3), "tY", tY.toFixed(3),
          "lateral", lateral);
      if (sFull >= 500 && sFull <= 2800 && sAct >= 260 &&
          oscX >= 3 && lateral) {
        const midY = recent.reduce((a, e) => a + e.wy, 0) / recent.length;
        const label = midY < 0.44 ? "HELLO" : "GOODBYE";
        if (this._emit(label, ts, events, [key])) return events;
      }
    }
    // NO : index+middle tips repeatedly tap the thumb
    if (frac("imp") > 0.5 && recentDur >= 450 && recentDur <= 2200) {
      const cyc = bandCycles(recent.map((e) => e.pinI), 0.30, 0.52);
      dbg(key, "NO", "cycles", cyc,
          "pins", recent.map((e) => e.pinI.toFixed(2)).join(","));
      if (cyc >= 2 && this._emit("NO", ts, events, [key])) {
        return events;
      }
    }
    // THANK YOU : committed from the early candidacy check above
    if (tyStrong && this._emit("THANK YOU", ts, events, [key])) {
      return events;
    }
    return events;
  }

  /**
   * Two-hand detectors: HELP (rise), NAME (taps), FRIEND (linked hold).
   * Runs on the IDENTITY-FREE pair telemetry stream, so handedness swaps
   * while the hands touch can never corrupt or misalign the series.
   */
  _pair(ts) {
    const P = this.pairBuf.slice(-40);
    const n = P.length;
    if (n < 8) return [];
    const events = [];
    const dur = P[n - 1].t - P[0].t;
    const frac = (k) => P.filter((e) => e[k]).length / n;
    const dbg = (...a) => {
      if (globalThis.ASL_DEBUG ||
          (typeof process !== "undefined" && process.env &&
           process.env.ASL_DEBUG)) {
        console.log("[motion]", ...a);
      }
    };

    // HELP : fist resting on a flat palm rises together
    if (frac("helpPose") > 0.6 && dur >= 320 && dur <= 1300) {
      let contact = 0;
      for (const e of P) if (e.wrGap < 3.4) contact++;
      const rise = P[0].cy - P[n - 1].cy;
      this.status = { kind: "help", pct: clamp(rise / 0.055, 0, 0.98) };
      dbg("pair HELP", frac("helpPose").toFixed(2), "dur", dur | 0,
          "contact", contact, "rise", rise.toFixed(3));
      if (contact / n > 0.6 && rise > 0.05 &&
          this._emit("HELP", ts, events)) {
        return events;
      }
    }

    // NAME : two H-hands tapping fingertips twice
    if (frac("namePose") > 0.6 && dur >= 280 && dur <= 2000) {
      const cyc = bandCycles(P.map((e) => e.tipGap), 1.5, 2.6);
      dbg("pair NAME cycles", cyc, "dur", dur | 0,
          "gaps", P.map((e) => e.tipGap.toFixed(1)).join(","));
      if (cyc >= 2 && this._emit("NAME", ts, events)) {
        return events;
      }
    }

    // FRIEND : linked index hooks held steady
    if (frac("friendPose") > 0.85 && dur >= 600) {
      const near = P.filter((e) => e.tipGap < 2.3).length / n;
      dbg("pair FRIEND", frac("friendPose").toFixed(2), "near",
          near.toFixed(2));
      if (near > 0.85 && this._emit("FRIEND", ts, events,
                                    Array.from(this.bufs.keys()))) {
        return events;
      }
    }
    return events;
  }
}

// -------------------------------------------------------------- stabilizer
/**
 * Majority-vote smoothing for static labels, tuned to feel deliberate:
 *   - ~0.4 s of consistent pose before anything types (12 frames @30fps);
 *   - a warm-up window after the hand (re)appears so entering gestures or
 *     search-waving never fires a stray letter;
 *   - after a commit the SAME label cannot fire again until the pose is
 *     released, so holding types exactly one character;
 *   - `progress` (0..1) lets the HUD show how close a commit is.
 */
export class Stabilizer {
  constructor(window = 12, votes = 9, cooldownFrames = 16, warmup = 12) {
    this.window = window;
    this.votes = votes;
    this.cooldownMax = cooldownFrames;
    this.warmupFrames = warmup;
    this.buf = [];
    this.cooldown = 0;
    this.warm = warmup;          // frames to ignore on first appearance
    this.holdAfterCommit = false; // waiting for the pose to be released
    this.lastCommitted = null;
    this.progress = 0;           // best-vote ratio inside current window
  }

  update(label) {
    this.progress = 0;
    if (label === null) {
      // Uncertainty is a missed vote, not hand loss. Age evidence out so
      // isolated dropouts are tolerated but prolonged uncertainty cannot commit.
      this.buf.push(null);
      if (this.buf.length > this.window) this.buf.shift();
      return null;
    }
    if (this.warm > 0) { this.warm--; return null; }
    if (this.cooldown > 0) { this.cooldown--; return null; }
    this.buf.push(label);
    if (this.buf.length > this.window) this.buf.shift();

    // require a fresh hold: the committed label must leave the window first
    if (this.holdAfterCommit) {
      const others =
        this.buf.filter((l) => l !== null && l !== this.lastCommitted).length;
      if (others >= Math.max(3, Math.floor(this.window / 2))) {
        this.holdAfterCommit = false;
        this.buf.length = 0;
        this.buf.push(label);
      } else {
        return null;
      }
    }

    const counts = {};
    let total = 0;
    for (const l of this.buf) { if (l === null) continue; counts[l] = (counts[l] || 0) + 1; total++; }
    if (!total) return null;
    const [best, n] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    this.progress = clamp(n / this.votes, 0, 0.97);

    if (this.buf.length >= Math.floor(this.window * 0.75) && n >= this.votes) {
      this.buf.length = 0;
      this.cooldown = this.cooldownMax;
      this.holdAfterCommit = true;
      this.lastCommitted = best;
      this.progress = 1;
      return best;
    }
    return null;
  }

  reset() {
    this.buf.length = 0;
    this.cooldown = 0;
    this.warm = this.warmupFrames;
    this.holdAfterCommit = false;
    this.progress = 0;
  }
}

// ------------------------------------------------------------ ASL engine
/**
 * Top-level per-frame API used by app.js.
 *
 *   const eng = new ASLEngine("LETTERS");
 *   const out = eng.update(tsMs, [{lm, handedness}, ...]);
 *     out.live       per-hand instantaneous reading
 *     out.commits    stable letters/numbers/words to append to the sentence
 *     out.motion     {events, status:{kind,pct,dir}}
 */
export class ASLEngine {
  constructor(mode = "LETTERS", options = {}) {
    const confidence = options.confidence ?? 0.66;
    if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1) {
      throw new RangeError('Confidence must be between zero and one.');
    }
    this.options = {confidence};
    this.mode = mode;
    this.motion = new MotionEngine();
    this.stab = new Stabilizer();
    this._prevMoving = false;
  }

  setMode(m) {
    if (m !== this.mode) {
      this.mode = m;
      this.stab.reset();
    }
  }

  /** @param {Array<{lm:Array<[number,number,number]>, wl:?Array, handedness:string}>} hands */
  update(ts, hands) {
    // SHAPE math runs on WORLD landmarks (metric 3D anchored to the hand --
    // no perspective flattening, so curves like C/O/hooks keep their shape).
    // MOTION paths stay in IMAGE space (screen movement is what matters).
    const shapeGeoms = [];
    const imgGeoms = [];
    for (const h of hands) {
      const src = h.wl && h.wl.length === 21 ? h.wl : h.lm;
      const shape = new HandGeom(src, h.handedness);
      shape.classifierPoints = h.rawWorld;
      shapeGeoms.push(shape);
      imgGeoms.push(new HandGeom(h.lm, h.handedness));
    }
    const out = {
      live: [],
      commits: [],
      dominant: null,
      stab: { progress: 0, need: this.stab.window },
      motion: { events: [], status: { kind: null, pct: 0 } },
    };

    for (const g of shapeGeoms) {
      const r = classifyStatic(g, this.mode);
      out.live.push({
        handedness: g.handedness,
        label: r ? r.label : null,
        conf: r ? r.conf : 0,
      });
    }

    const mo = this.motion.update(ts, imgGeoms, this.mode);
    // Character modes must never commit whole-word motion gestures (e.g. a
    // moving A fist triggering YES). Only J/Z are motion-based letters.
    out.motion.events = hands.length && this.mode === 'LETTERS'
      ? mo.events.filter(label => label === 'J' || label === 'Z') : [];
    out.motion.status = this.motion.status;
    out.motion.point = this.motion.point;
    out.motion.moving = this.motion.moving;
    out.motion.shape = this.motion.shapeName || "";

    // Actual hand loss/identity transitions reset history; movement and
    // confidence dips age the vote window without restarting warm-up.
    if (!hands.length || mo.resetStatics) this.stab.reset();

    // stabilised static reading from the dominant (largest) hand.
    // Gates, in order of strictness:
    //   confidence >= 0.66  (ambiguous poses stay silent)
    //   hand not moving     (statics are HELD, never flicked)
    //   not in pair zone    (two-hand signs own the interaction space)
    if (shapeGeoms.length && !this.motion.pairZone) {
      const dom = shapeGeoms.reduce((a, b) => (a.S >= b.S ? a : b));
      const r = classifyStatic(dom, this.mode);
      const ok = r && r.conf >= (r.threshold ?? this.options.confidence) && !mo.suppress.has(r.label);
      const calm = ok && !this.motion.moving && !mo.resetStatics;
      out.dominant = {
        label: calm ? r.label : null,
        conf: r ? r.conf : 0,
        handedness: dom.handedness,
      };
      const c = this.stab.update(calm ? r.label : null);
      out.stab.progress = this.stab.progress;
      out.confirmed = c || (calm && this.stab.holdAfterCommit && this.stab.lastCommitted === r.label ? r.label : null);
      if (out.confirmed) out.stab.progress = 1;
      if (c) out.commits.push(c);
    } else {
      out.dominant = null;
      this.stab.update(null);
    }

    for (const w of out.motion.events) out.commits.push(w);
    return out;
  }
}

// --------------------------------------------------------------- UI guide
export const GUIDE_GROUPS = [
  {
    name: "Letters // hold steady",
    items: [
      ["A", "fist, thumb beside"], ["B", "4 fingers up, together"],
      ["C", "curved C aperture"], ["D", "index up, middle touches thumb"],
      ["E", "tips folded low"], ["F", "thumb-index OK ring"],
      ["G", "index sideways under thumb"], ["H", "two fingers sideways"],
      ["I", "pinky up"], ["K", "V + thumb between"],
      ["L", "index + thumb right angle"], ["M", "thumb in 3rd gap"],
      ["N", "thumb in 2nd gap"], ["O", "round O"],
      ["P", "K pointing down"], ["Q", "index+thumb down"],
      ["R", "crossed fingers"], ["S", "thumb across fist front"],
      ["T", "thumb in 1st gap"], ["U", "2 fingers together up"],
      ["V", "2 fingers spread"], ["W", "3 fingers spread"],
      ["X", "hooked index"], ["Y", "thumb + pinky"],
    ],
  },
  {
    name: "Numbers 0-9",
    items: [
      ["1", "index up"], ["2", "V shape"], ["3", "thumb+2 fingers"],
      ["4", "4 up, thumb in"], ["5", "open palm"],
      ["6", "pinky touches thumb"], ["7", "ring touches thumb"],
      ["8", "middle touches thumb"], ["9", "index touches thumb (F)"],
      ["0", "O shape"],
    ],
  },
  {
    name: "Motion signs",
    items: [
      ["J", "pinky draws a J in the air"],
      ["Z", "index draws a Z in the air"],
    ],
  },
];





