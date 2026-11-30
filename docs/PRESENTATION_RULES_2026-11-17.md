# Letter and number tolerance update

Changed the existing `frontend/js/asl_engine.js`; no new app, layout change, neural-network training, or test-set evaluation. The app has 24 static letters plus separate motion rules for J and Z. The previously linked example repository's 24-letter limitation does not describe the full capabilities of this app.

## Findings and changes

| Finding | Implemented correction | Overlap protection |
|---|---|---|
| The palm-axis thumb projection reflected only the axis for left hands, not the displacement being projected. This changed thumb zones under reflection. | Use both vectors in their original common coordinate frame. | Dot-product invariance tested under left/right reflection and roll; M/N/T zone boundaries unchanged. |
| Relaxed index dominance could report `1` before checking a real two-finger `2` with reaches .92/.92. | Check the two-finger family first. | Two extended fingers still required; sideways/downward poses rejected as `2`. |
| Extension required reach >.88 and mean joint cosine >.74. Additional pair rules required .90/.93 even after passing extension. | Modest tolerance: reach >.86 and mean cosine >.70; remove redundant pair-length gates. | Both independent extension tests retained; curled fingers must remain unextended. |
| H/G sideways cutoffs .62/.58 treated an upright hand tilted roughly 36–39 degrees as horizontal. | Use .78 for static H/G and number-2 sideways boundary. | Strongly horizontal H/G remain distinct; downward P checked before horizontal H. |
| Pinch cutoffs .34 (and .36 for 6) rejected near contact, while numeric pinch rules did not require the pinching finger to be curled. | Allow distance <.38 palm units for F/6/7/8/9. | Pinching finger must not be extended; all other three must be extended; its distance must be at least .12 palm units closer than every other fingertip. |
| Matching O poses with max fingertip distance >.39 scored below .66; matching C apertures below about .858 did too. | Floor the score for an already matched C/O at .72. | Original geometric matching conditions unchanged; no global confidence-gate reduction. These scores remain heuristic, not probabilities. |
| Crossed-finger detection used screen X ordering and could change on hand roll. | Compare fingertip ordering projected onto the knuckle-row direction. | Existing maximum crossing gap retained. |

The .66 static commit gate, twelve-frame warmup, nine-of-twelve vote, motion suppression and sixteen-frame cooldown are unchanged. A pose can still be rejected because it is moving, two hands enter a pair-sign region, or the hold is too short. These changes address specific rule defects; they do not establish that every rejection is a threshold problem.

## Presentation shortlist — candidates, not verified live guarantees

Use the existing **LETTERS** or **NUMBERS** mode as appropriate. Some handshapes share meanings across categories; correct mode is essential.

| Letter | Geometric reason to rehearse it | Main distinction to preserve |
|---|---|---|
| B | Four extended fingers, thumb tucked | Keep fingers together; spread plus thumb-out becomes 5 |
| F | Thumb/index contact, other three fingers extended | Keep the middle/ring/pinky clear of the pinch |
| I | Only pinky extended | Keep thumb tucked to avoid Y |
| L | Index and thumb extended | Keep the index upright and thumb lateral to avoid G/Q |
| U | Index/middle extended and close together | Fingers together; separate clearly for V |
| V | Index/middle extended and spread | Keep thumb tucked; a raised intervening thumb can indicate K |
| W | Index/middle/ring extended, pinky folded | Separate the extended fingers and fold the pinky |
| Y | Pinky and thumb extended | Fold index/middle/ring |

| Number | Geometric reason to rehearse it | Main distinction to preserve |
|---|---|---|
| 1 | Index extended, neighbors folded | Do not half-raise middle finger |
| 2 | Index/middle extended and spread | Keep thumb tucked and fingers generally upright |
| 3 | Thumb/index/middle extended | Keep ring/pinky folded |
| 4 | Four fingers extended, thumb tucked | Thumb-out changes it to 5 |
| 5 | Four fingers and thumb extended | Show thumb clearance |
| 9 | Thumb/index contact, other three fingers extended | Use NUMBERS mode; same family as letter F |

Closed-hand M/N/T/S/A/E, curved C/O/0, crossed R, hooked X, directional G/H/K/P/Q, and moving J/Z are lower-priority for an unrehearsed demo because their rules depend on finer landmark distinctions or trajectories. This is a code-based ranking, not measured per-class success. 6/7/8 also need reliable independent finger control and visible contact, so they are not in the initial six-number shortlist.

For actual stage qualification, use the existing validation panel on the presentation camera: at least ten attempts per shortlisted target, including hand removal between attempts and deliberate transitions. Record wrong outputs, abstentions, duplicate outputs and confusion with the neighboring signs in the tables. Repeat at normal pace and slight tilt. Hold initially for roughly a second at 30 processed FPS (longer at lower FPS). Passing a small rehearsal does not guarantee future error-free recognition; do not describe the shortlist as empirically reliable until it is recorded.

## Checks and reversal

590 synthetic regression cases passed. They cover eight shortlisted letters under reflection, ±20-degree roll and small seeded coordinate perturbations; digits 1–5 under reflection, ±25-degree roll and three scales; plus pinch ambiguity, 1/2 ordering, C/O commit scores and H/R/P boundaries. Cases using direct feature perturbations test decision boundaries, not human anatomical validity or MediaPipe extraction quality. Existing 38 voting tests, four output-flow tests, capture/validation checks and the translator hand-loss test also passed. There were no labeled live recordings available for a before/after accuracy estimate.

Run:

```powershell
node --experimental-default-type=module frontend/js/asl_rules.test.mjs
```

Reload the app page to load the revised engine. The exact pre-change engine was saved at `results/rule_tolerance_2026-11-17/asl_engine.before.js` (SHA256 `ed127ebc6976f798371ca7c09c4ff03770e42ecb1f1cc179bd434f5a3650a79c`). To undo this update alone, before any further engine edits:

```powershell
Copy-Item -LiteralPath results/rule_tolerance_2026-11-17/asl_engine.before.js -Destination frontend/js/asl_engine.js
```

The baseline model, labels, word threshold, and other prior project changes are preserved.
