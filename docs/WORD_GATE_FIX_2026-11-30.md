# Word confirmation correction — 2026-11-30

User reports AGAIN, BIG, BIRD, BLACK, BOOK and BORED work live; BAD, BATHROOM, BEAUTIFUL and BLUE do not. These are user observations, not measured accuracy.

Confirmed defects fixed:
- TemporalGate claimed 2-of-3 but cleared votes on every rejected window. Null now occupies a vote slot; two accepted matching labels can confirm across one missed window. Evidence expires within three windows. Uncertainty alone does not release the duplicate latch; physical hand loss still resets the gate.
- Holistic UI previously said Hold to confirm for every rejected response. It now distinguishes uncertainty/out-of-vocabulary from a valid candidate awaiting consensus.
- API returns rejected candidate, top-three scores, threshold and rejection reason for diagnosis, without passing rejected candidates to sentence/speech. Holistic responses now reach the existing opt-in validation recorder. No extra panel added.

No weights, preprocessing, or confidence thresholds changed. Backup: results/word_gate_fix_2026-11-30. No test-set evaluation performed. Tests: temporal gate, real holistic loop (stale response, rejection display, confirmation), four API tests passed. Live accuracy of the four failing words remains unverified and cannot be inferred from these tests. Restart backend to load diagnostic response fields; refresh browser for JS changes.
