/**
 * Fixture verification for web/asl_engine.js — every letter, digit,
 * motion sign and two-hand sign, including the D-vs-1 discriminator.
 * Run:  node scripts/test_asl_engine.mjs
 */
import {
  ASLEngine, HandGeom, classifyStatic,
  orbitAnalysis, segments, looksLikeZ, looksLikeJ, oscillations, bandCycles,
  I_TIP, P_TIP,
} from "../web/asl_engine.js";

// ---------- synthetic-hand builders (made y-UP, flipped to image coords) --
// Real MediaPipe hands occupy ~0.1-0.25 of the frame; K scales fixtures to
// that size so absolute-threshold detectors behave realistically.
const K = 0.09;
const BASES = { i: [0.44, 1.05], m: [0.16, 1.15], r: [-0.13, 1.04], p: [-0.42, 0.92] };

const fExt = (x, y) => [[x, y], [x + 0.02, y + 0.55], [x + 0.03, y + 1.00], [x + 0.05, y + 1.35]];
const fFlat = (x, y) => [[x, y], [x + 0.02, y + 0.18], [x + 0.02, y - 0.05], [x + 0.03, y - 0.28]];
const fHook = (x, y) => [[x, y], [x + 0.02, y + 0.50], [x + 0.10, y + 0.86], [x + 0.16, y + 0.66]];
const fArch = (x, y, tx, ty) => {
  const px = x + 0.06, py = y + 0.50;
  return [[x, y], [px, py],
          [px + (tx - px) * 0.5, py + (ty - py) * 0.5], [tx, ty]];
};
const fDown = (x, y) => [[x, y], [x - 0.02, y - 0.50], [x - 0.03, y - 0.95], [x - 0.05, y - 1.30]];

const THUMB = {
  // beside / outside the fist on the index side (plain A, fists)
  folded:  [[0.62, 0.70], [0.72, 0.92], [0.78, 1.08], [0.80, 1.24]],
  // laid across the fingertips (clamped "1", wrap holds)
  across:  [[-0.25, 0.95], [-0.10, 1.25], [0.10, 1.45], [0.30, 1.58]],
  // thumbs-up
  up:      [[-0.15, 0.90], [-0.18, 1.35], [-0.20, 1.75], [-0.22, 2.10]],
  // fully out to the side (L / Y)
  out:     [[-0.30, 0.75], [-0.55, 0.95], [-0.80, 1.10], [-1.05, 1.20]],
  // reaching up to meet the middle fingertip (D / O ring anchor)
  toMid:   [[-0.20, 0.68], [-0.02, 0.86], [0.18, 1.04], [0.34, 1.26]],
  // raised between index & middle (K)
  kBetween:[[-0.18, 0.85], [-0.08, 1.25], [0.08, 1.55], [0.22, 1.80]],
  // parallel above a sideways index (G)
  gTop:    [[-0.10, 0.60], [0.45, 0.80], [1.00, 0.92], [1.55, 1.02]],
  // tucked into gap 1 / 2 / 3 (T / N / M) and low across tips (S)
  tT:      [[-0.10, 0.78], [0.02, 1.00], [0.16, 1.22], [0.28, 1.42]],
  tN:      [[-0.14, 0.76], [-0.02, 0.96], [0.06, 1.14], [0.10, 1.32]],
  tM:      [[-0.30, 0.72], [-0.24, 0.90], [-0.18, 1.05], [-0.12, 1.22]],
  tS:      [[-0.30, 0.70], [-0.16, 0.82], [0.00, 0.88], [0.02, 0.78]],
  // resting centrally over folded tips (E)
  eRest:   [[0.10, 0.72], [0.30, 0.90], [0.44, 0.98], [0.54, 0.95]],
  // out to an angled side (digit 3 / 5 counting thumb)
  three:   [[0.55, 0.70], [0.85, 0.95], [1.02, 1.20], [1.15, 1.45]],
  // curled wide aperture (C)
  cCurve:  [[-0.15, 0.70], [-0.50, 0.95], [-0.68, 1.18], [-0.70, 1.50]],
};

function build({ t = "folded", i, m, r, p } = {}) {
  const lm = [[0, 0], ...THUMB[t],
              ...(i || fFlat(...BASES.i)),
              ...(m || fFlat(...BASES.m)),
              ...(r || fFlat(...BASES.r)),
              ...(p || fFlat(...BASES.p))];
  return lm.map(([x, y]) => [x * K, -y * K, 0]);
}
/** Pair of horizontal adjacent fingers (H / NAME). */
function pairSide(x0, y0, dy) {
  const blk = (bx, by) => [[bx, by], [bx + 0.50, by + 0.02],
                           [bx + 0.95, by + 0.03], [bx + 1.30, by + 0.05]];
  return [blk(x0, y0), blk(x0 - 0.04, y0 - dy)];
}

export const LETTERS = {
  A: build({}),
  B: build({ i: fExt(...BASES.i), m: fExt(...BASES.m),
             r: fExt(...BASES.r), p: fExt(...BASES.p) }),
  C: build({ t: "cCurve",
             i: fArch(...BASES.i, 0.25, 1.60),
             m: fArch(...BASES.m, 0.15, 1.85),
             r: fArch(...BASES.r, -0.20, 1.90),
             p: fArch(...BASES.p, -0.60, 1.75) }),
  D: build({ t: "toMid", i: fExt(...BASES.i),
             m: fArch(...BASES.m, 0.30, 1.50),
             r: fArch(...BASES.r, 0.05, 1.35),
             p: fArch(...BASES.p, -0.25, 1.25) }),
  E: build({ t: "eRest",
             i: fArch(...BASES.i, 0.30, 0.70),
             m: fArch(...BASES.m, 0.10, 0.62),
             r: fArch(...BASES.r, -0.15, 0.60),
             p: fArch(...BASES.p, -0.40, 0.55) }),
  F: build({ t: "toMid", i: fArch(...BASES.i, 0.28, 1.06),
             m: fExt(...BASES.m), r: fExt(...BASES.r), p: fExt(...BASES.p) }),
  G: build({ t: "gTop", i: [[0.44, 1.05], [0.94, 1.07], [1.39, 1.08], [1.74, 1.10]] }),
  H: (() => {
    const [ii, mm] = pairSide(0.44, 1.05, 0.26);
    return build({ i: ii, m: mm });
  })(),
  I: build({ p: fExt(...BASES.p) }),
  K: build({ t: "kBetween", i: fExt(0.62, 1.02), m: fExt(-0.02, 1.18) }),
  L: build({ t: "out", i: fExt(...BASES.i) }),
  O: build({ t: "toMid",
             i: fArch(...BASES.i, 0.30, 1.45),
             m: fArch(...BASES.m, 0.10, 1.42),
             r: fArch(...BASES.r, -0.12, 1.38),
             p: fArch(...BASES.p, -0.26, 1.34) }),
};

Object.assign(LETTERS, {
  // fingers hanging image-DOWN from a knuckle row just below the wrist
  P: build({ t: "kBetween",
             i: [[0.44, -0.18], [0.42, -0.68], [0.41, -1.13], [0.39, -1.48]],
             m: [[0.16, -0.20], [0.14, -0.70], [0.13, -1.15], [0.11, -1.50]] }),
  Q: build({ t: "gTop",
             i: [[0.44, -0.18], [0.42, -0.68], [0.41, -1.13], [0.39, -1.48]] }),
  R: (() => {  // middle crosses over the index
    const ii = fExt(...BASES.i);
    const mm = [[0.50, 1.15], [0.42, 1.70], [0.34, 2.05], [0.30, 2.40]];
    return build({ i: ii, m: mm });
  })(),
  S: build({ t: "tS" }),
  T: build({ t: "tT" }),
  U: build({ i: fExt(...BASES.i), m: fExt(...BASES.m) }),
  V: build({ i: fExt(0.62, 1.02), m: fExt(-0.05, 1.18) }),
  W: build({ i: fExt(...BASES.i), m: fExt(...BASES.m),
             r: fExt(...BASES.r), p: fFlat(...BASES.p) }),
  X: build({ i: fHook(...BASES.i) }),
  Y: build({ t: "out", p: fExt(...BASES.p) }),
});
// gap-tucked thumbs for M / N (kept out of the shared map above for clarity)
LETTERS.M = build({ t: "tM" });
LETTERS.N = build({ t: "tN" });

export const NUMBERS = {
  0: LETTERS.O,
  1: (() => {   // bare "1": index up, others FLAT-folded deep into palm,
                // thumb clamped across the fist (this must NOT read D)
    const flat = (x, y) => [[x, y], [x + 0.02, y + 0.14], [x - 0.04, y - 0.10], [x - 0.10, y - 0.34]];
    return build({ t: "across", i: fExt(...BASES.i),
                   m: flat(...BASES.m), r: flat(...BASES.r), p: flat(...BASES.p) });
  })(),
  2: LETTERS.V,
  3: build({ t: "three", i: fExt(...BASES.i), m: fExt(...BASES.m) }),
  4: build({ i: fExt(...BASES.i), m: fExt(...BASES.m),
             r: fExt(...BASES.r), p: fExt(...BASES.p) }),
  5: build({ t: "three", i: fExt(0.62, 1.02), m: fExt(0.16, 1.20),
             r: fExt(-0.30, 1.08), p: fExt(-0.62, 0.94) }),
  6: build({ p: fArch(...BASES.p, 0.76, 1.20),
             i: fExt(...BASES.i), m: fExt(...BASES.m), r: fExt(...BASES.r) }),
  7: build({ r: fArch(...BASES.r, 0.78, 1.22),
             i: fExt(...BASES.i), m: fExt(...BASES.m), p: fExt(...BASES.p) }),
  8: build({ m: fArch(...BASES.m, 0.76, 1.20),
             i: fExt(...BASES.i), r: fExt(...BASES.r), p: fExt(...BASES.p) }),
  9: LETTERS.F,
};

// ----------------------------------------------------------------- runner
function main() {
let pass = 0, fail = 0;
const failures = [];
function check(tag, expected, got) {
  if (got === expected || (expected === null && got === undefined)) {
    pass++;
    console.log(`[PASS] ${tag.padEnd(22)} -> ${got}`);
  } else {
    fail++;
    failures.push(`${tag}: want ${JSON.stringify(expected)} got ${JSON.stringify(got)}`);
    console.log(`[FAIL] ${tag.padEnd(22)} -> ${got} (want ${expected})`);
  }
}

console.log("== STATIC LETTERS (LETTERS mode) ==");
for (const [L, lm] of Object.entries(LETTERS)) {
  const g = new HandGeom(lm, "Right");
  const r = classifyStatic(g, "LETTERS");
  check(`letter ${L}`, L, r ? r.label : null);
}

console.log("\n== STATIC DIGITS (NUMBERS mode) ==");
for (const [d, lm] of Object.entries(NUMBERS)) {
  const g = new HandGeom(lm, "Right");
  const r = classifyStatic(g, "NUMBERS");
  check(`digit ${d}`, String(d), r ? r.label : null);
}

console.log("\n== D vs 1 / shared-shape semantics ==");
{
  const dG = new HandGeom(LETTERS.D, "Right");
  const oneG = new HandGeom(NUMBERS[1], "Right");
  check("D in LETTERS", "D", classifyStatic(dG, "LETTERS")?.label ?? null);
  check("D in NUMBERS reads 1", "1",
        classifyStatic(dG, "NUMBERS")?.label ?? null);
  check("bare-1 in NUMBERS", "1",
        classifyStatic(oneG, "NUMBERS")?.label ?? null);
  check("bare-1 works in LETTERS mode too", "1",
        classifyStatic(oneG, "LETTERS")?.label ?? null);
  check("V in NUMBERS reads 2", "2",
        classifyStatic(new HandGeom(LETTERS.V, "Right"), "NUMBERS")?.label ?? null);
  check("F shape in NUMBERS reads 9", "9",
        classifyStatic(new HandGeom(LETTERS.F, "Right"), "NUMBERS")?.label ?? null);
}

console.log("\n== ROTATION ROBUSTNESS (+/-15 deg roll) ==");
function rotate(lm, deg) {
  const a = (deg * Math.PI) / 180;
  const c = Math.cos(a), s = Math.sin(a);
  return lm.map(([x, y, z]) => [x * c - y * s, x * s + y * c, z]);
}
const ROT_SAFE = ["A","B","C","D","E","F","I","L","M","N","O","S","T","U","V","W","Y"];
let rotPass = 0, rotFail = 0;
for (const L of ROT_SAFE) {
  let ok = true;
  for (const deg of [-15, 15]) {
    const g = new HandGeom(rotate(LETTERS[L], deg), "Right");
    const r = classifyStatic(g, "LETTERS");
    if (!r || r.label !== L) ok = false;
  }
  if (ok) { rotPass++; console.log(`[PASS] rot-stable ${L}`); }
  else { rotFail++; failures.push(`rotation: ${L} unstable`); console.log(`[FAIL] rot-stable ${L}`); }
}

console.log("\n== REALISM: real-hand proportions (short phalanges) ==");
{
  // A real pinky's joint chain is only ~0.8x palm length and the ring
  // ~0.9x -- under the old absolute thresholds they could NEVER read as
  // "extended". Reach normalisation must keep every one of these working.
  function shrinkBlock(lm, start, factor) {
    const a = lm[start];
    return lm.map((q, i) => (i < start ? q : [
      a[0] + (q[0] - a[0]) * factor,
      a[1] + (q[1] - a[1]) * factor,
      q[2],
    ]));
  }
  const cases = [];
  for (const L of ["Y", "I", "W", "V", "U", "B", "K", "R"]) {
    cases.push([`letter ${L} (pinky 0.78x)`, L,
                shrinkBlock(LETTERS[L], 17, 0.78), "LETTERS"]);
  }
  cases.push(["letter W (ring+pinky short)", "W",
              shrinkBlock(shrinkBlock(LETTERS.W, 17, 0.78), 13, 0.86),
              "LETTERS"]);
  cases.push(["letter F (ring+pinky short)", "F",
              shrinkBlock(shrinkBlock(LETTERS.F, 17, 0.78), 13, 0.86),
              "LETTERS"]);
  cases.push(["digit 6 (pinky short)", "6",
              shrinkBlock(NUMBERS[6], 17, 0.78), "NUMBERS"]);
  // Relaxed real-world "1": neighbours hang HALF-raised, not fully fisted
  const looseOne = build({ t: "across", i: fExt(...BASES.i),
    m: [[0.16, 1.15], [0.20, 1.45], [0.16, 1.15], [0.10, 0.90]] });
  cases.push(["loose-1 LETTERS", "1", looseOne, "LETTERS"]);
  cases.push(["loose-1 NUMBERS", "1", looseOne, "NUMBERS"]);
  cases.push(["digit I=1 alt", "Y",
              shrinkBlock(LETTERS.Y, 17, 0.7), "LETTERS"]);
  for (const [tag, want, lm, mode] of cases) {
    const r = classifyStatic(new HandGeom(lm, "Right"), mode);
    check(tag, want, r ? r.label : null);
  }
}

// ------------------------------------------------------------ motion tests
function translate(lm, dx, dy) {
  return lm.map(([x, y, z]) => [x + dx, y + dy, z]);
}
function scaleAbout(lm, s, cx = 0.5, cy = 0.5) {
  return lm.map(([x, y, z]) => [cx + (x - cx) * s, cy + (y - cy) * s, z]);
}
/** Feed landmark frames through a fresh engine; return committed words. */
function play(frames) {
  const eng = new ASLEngine("LETTERS");
  const words = [];
  frames.forEach((lm, k) => {
    const out = eng.update(2000 + k * 33,
                           lm ? [{ lm, handedness: "Right" }] : []);
    for (const c of out.commits) {
      if (c.length > 1 || "JZ".includes(c)) words.push(c);
    }
  });
  return words;
}
function orbitFrames(shapeLM, radius, dir, turns = 1.05, n = 46) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const phi = dir * (i / (n - 1)) * turns * 2 * Math.PI;
    // dir=-1 sweeps screen-clockwise: x=R sin(phi), y=-R cos(phi)
    out.push(translate(shapeLM,
                       0.5 + radius * Math.sin(phi),
                       0.60 - radius * Math.cos(phi)));
  }
  return out;
}

console.log("\n== MOTION SIGNS ==");
{
  const flatB = build({ t: "folded", i: fExt(...BASES.i), m: fExt(...BASES.m),
                        r: fExt(...BASES.r), p: fExt(...BASES.p) });
  const fist = build({});
  const idxUp = build({ t: "across", i: fExt(...BASES.i) });
  const pinkyUp = build({ t: "folded", p: fExt(...BASES.p) });

  // dir=+1 sweeps screen-CLOCKWISE (top -> right -> bottom)
  check("PLEASE (open-B circle CW)",
        true, play(orbitFrames(flatB, 0.07, +1)).includes("PLEASE"));
  check("SORRY (fist circle CCW)",
        true, play(orbitFrames(fist, 0.07, -1)).includes("SORRY"));

  // Z : right / down-left / right (fast enough to resolve 4-frame segments)
  const tip0 = idxUp[I_TIP];
  const zPath = [];
  let zx = 0.42, zy = 0.30;
  for (const [dx, dy] of [[+0.140, 0], [-0.100, +0.120], [+0.140, 0]]) {
    for (let i = 0; i < 9; i++) {
      zx += dx / 9; zy += dy / 9;
      zPath.push(translate(idxUp, zx - tip0[0], zy - tip0[1]));
    }
  }
  check("Z zig-zag", true, play(zPath).includes("Z"));

  // J : pinky drops then hooks back
  const ptip0 = pinkyUp[P_TIP];
  const jPath = [];
  let jx = 0.55, jy = 0.25;
  for (let i = 0; i < 14; i++) { jy += 0.160 / 14;
    jPath.push(translate(pinkyUp, jx - ptip0[0], jy - ptip0[1])); }
  for (let i = 0; i < 8; i++) { jx -= 0.110 / 8; jy += 0.004;
    jPath.push(translate(pinkyUp, jx - ptip0[0], jy - ptip0[1])); }
  check("J hook", true, play(jPath).includes("J"));

  // YES : fist nod
  const yesPath = [];
  for (let i = 0; i < 34; i++) {
    yesPath.push(translate(fist, 0.5,
                 0.55 + 0.028 * Math.sin((i / 33) * 4 * Math.PI)));
  }
  check("YES nod", true, play(yesPath).includes("YES"));

  // HELLO (shake high) vs GOODBYE (shake low)
  const shake = (y0) => {
    const fr = [];
    for (let i = 0; i < 40; i++) {
      fr.push(translate(flatB, 0.45 + 0.05 * Math.sin((i / 39) * 5 * Math.PI), y0));
    }
    return fr;
  };
  check("HELLO wave (head height)", true, play(shake(0.30)).includes("HELLO"));
  check("GOODBYE rock (mid)", true, play(shake(0.62)).includes("GOODBYE"));

  // NO : pinch taps (thumb tip oscillates against index tip)
  const noBase = build({ t: "folded", i: fExt(...BASES.i), m: fExt(...BASES.m) });
  const it = noBase[I_TIP];
  const noPath = [];
  // offsets are in scaled-landmark units: pinch = offset / S
  for (const pin of [0.031, 0.060, 0.031, 0.060, 0.031]) {
    for (let rep = 0; rep < 4; rep++) {
      noPath.push(noBase.map((q, qi) =>
        qi === 4 ? [it[0] + pin, it[1], 0] : q));
    }
  }
  check("NO tap-tap", true, play(noPath).includes("NO"));

  // THANK YOU : flat hand at CHIN height pushes away (grows in frame)
  const tyPath = [];
  for (let i = 0; i < 16; i++) {
    tyPath.push(scaleAbout(translate(flatB, 0.5, 0.55), 1 + i * 0.015));
  }
  check("THANK YOU push", true, play(tyPath).includes("THANK YOU"));

  // A forehead-height push must NEVER read as THANK YOU
  const forePath = [];
  for (let i = 0; i < 16; i++) {
    forePath.push(scaleAbout(translate(flatB, 0.5, 0.26), 1 + i * 0.015));
  }
  check("forehead push rejected", true,
        !play(forePath).includes("THANK YOU"));
}

console.log("\n== TWO-HAND SIGNS ==");
function feedPair(frames) {
  const eng = new ASLEngine("LETTERS");
  const words = [];
  frames.forEach((hands, k) => {
    const out = eng.update(15000 + k * 33,
      hands.map((lm, hi) => ({ lm, handedness: hi === 0 ? "Right" : "Left" })));
    words.push(...out.commits);
  });
  return words;
}
{
  // HELP : fist resting on flat palm rises together
  const fistA = translate(build({}), 0.44, 0.55);
  const flatPalm = translate(
    build({ t: "up", i: fExt(0.62, 1.02), m: fExt(0.16, 1.20),
            r: fExt(-0.30, 1.08), p: fExt(-0.62, 0.94) }), 0.56, 0.58);
  const helpFrames = [];
  for (let i = 0; i < 26; i++) {
    helpFrames.push([translate(fistA, 0, -0.0032 * i),
                     translate(flatPalm, 0, -0.0032 * i)]);
  }
  check("HELP rise", true, feedPair(helpFrames).includes("HELP"));

  // NAME : two H hands tapping tips twice
  const [hIdx, hMid] = pairSide(0.44, 1.05, 0.26);
  const handH = build({ t: "across", i: hIdx, m: hMid });
  const savg = new HandGeom(handH, "Right").S;
  const tipA = handH[I_TIP];
  const nameFrames = [];
  for (let i = 0; i < 30; i++) {
    const ratio = [3.2, 2.8, 1.3, 1.15, 3.2, 3.4, 3.0, 1.3, 1.15, 3.2][
      Math.min(Math.floor(i / 3), 9)];
    // identical hand copies shifted apart -> fingertip gap == ratio * savg
    nameFrames.push([handH, translate(handH, ratio * savg, 0)]);
  }
  check("NAME tap-tap", true, feedPair(nameFrames).includes("NAME"));

  // FRIEND : linked hooks held steady
  const hookHand = build({ i: fHook(...BASES.i) });
  const friendFrames = [];
  for (let i = 0; i < 26; i++) {
    friendFrames.push([hookHand, translate(hookHand, 0.15, 0.01)]);
  }
  check("FRIEND linked hold", true,
        feedPair(friendFrames).includes("FRIEND"));
}

console.log("\n== PATH-PRIMITIVE SANITY ==");
{
  const orbPts = [];
  for (let i = 0; i < 40; i++) {
    const phi = (i / 39) * 2 * Math.PI;
    orbPts.push({ x: 0.5 + 0.07 * Math.sin(phi),
                  y: 0.60 - 0.07 * Math.cos(phi) });
  }
  check("orbitAnalysis CW is negative", true, orbitAnalysis(orbPts).sum < 0);
}
check("oscillations counts nods", true,
      oscillations([0, .02, 0, -.02, 0, .02, 0, -.02, 0], 0.014) >= 3);
check("bandCycles counts taps", true,
      bandCycles([0.7, 0.2, 0.7, 0.2, 0.7], 0.3, 0.5) === 2);

console.log("\n================ SUMMARY =================");
console.log(`static checks : ${pass} pass / ${fail} fail`);
console.log(`rotation set  : ${rotPass} stable / ${rotFail} unstable`);
if (fail + rotFail > 0) {
  console.log("\nFAILURES:");
  for (const f of failures) console.log("  - " + f);
  process.exit(1);
}
console.log("ALL CHECKS PASSED");
}

// Run the suite only when executed directly (import-safe for debugging).
import { pathToFileURL } from "node:url";
if (process.argv[1] &&
    import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
