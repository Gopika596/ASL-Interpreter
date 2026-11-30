/**
 * Pure voting + cooldown state machine for V4 word predictions.
 *
 * This module is intentionally DOM-free (constants + pure state transitions
 * only) so the voting logic can be unit-tested in Node (see voting.test.js)
 * without a browser. `translator.js` delegates `stabilizeWord` to `voteWord`,
 * and both `translator.js` and `websocket.js` reset through
 * `resetVoteState`, so the decision half of the contract lives here and the
 * reset half lives here too.
 *
 * Contract (mirrors the backend GestureStabilizer intent):
 *   - accumulate a rolling window of the last WORD_VOTE_WINDOW labels;
 *   - commit a label only when >= WORD_VOTE_REQUIRED of the window agree;
 *   - after a commit, enter a WORD_COMMIT_COOLDOWN;
 *   - a single held sign cannot produce repeated sentence commits: after
 *     committing a label, further predictions naming that same label are
 *     ignored until a different label is observed. The cooldown alone cannot
 *     do this, because skipped responses are dropped rather than counted, so
 *     the window would simply refill with the same label.
 *   - null / undefined / low-confidence (label stripped by the backend) labels
 *     are ignored and never enter the vote buffer.
 */
// Current configuration. Historical validation used a prefix proxy, not real
// camera streams: it does not establish that 1/1 beats 4/5 in live use.
export const WORD_VOTE_WINDOW = 1;
export const WORD_VOTE_REQUIRED = 1;
export const WORD_COMMIT_COOLDOWN = 2; // prediction-responses to skip right after a commit

/**
 * @typedef {{votes: string[], cooldown: number, lastCommitted: string|null}} VoteState
 */

/**
 * Build a fresh vote state.
 * @returns {VoteState}
 */
export function createVoteState() {
    return { votes: [], cooldown: 0, lastCommitted: null };
}

/**
 * Reset helper shared by the hand-loss / disconnect paths, so the fields that
 * make up the vote state are named in exactly one place.
 * @returns {VoteState}
 */
export function resetVoteState() {
    return createVoteState();
}

/** True only on the transition from an observed hand to no hands. */
export function shouldResetAfterHandLoss(handsPresent, hadHands) {
    return Boolean(hadHands) && !Boolean(handsPresent);
}

/**
 * Advance the voting state by one label.
 *
 * @param {string|null|undefined} label - latest model label (falsy => ignored)
 * @param {VoteState} voteState - current state (not mutated)
 * @returns {{committed: string|null, displayed: string|null, state: VoteState}}
 *   `committed` is the winning label when consensus is reached, else null.
 */
export function voteWord(label, voteState) {
    if (!label) {
        // Low-confidence / empty prediction clears the live display while
        // retaining the latch so a held accepted sign cannot be recommitted.
        return { committed: null, displayed: null, state: voteState };
    }
    if (voteState.cooldown > 0) {
        // Post-commit lockout: skip this response, count it down.
        return {
            committed: null,
            displayed: voteState.lastCommitted,
            state: { ...voteState, cooldown: voteState.cooldown - 1 },
        };
    }
    if (voteState.lastCommitted !== null) {
        if (label === voteState.lastCommitted) {
            // The sign we already committed is still being held. Ignoring it
            // here is what makes one held sign mean one sentence entry.
            return { committed: null, displayed: voteState.lastCommitted, state: voteState };
        }
        // A different sign was observed, so the hold is over and this label
        // may open a fresh window.
        voteState = { ...voteState, lastCommitted: null };
    }

    const votes = voteState.votes.concat(label);
    if (votes.length > WORD_VOTE_WINDOW) votes.shift();

    if (votes.length === WORD_VOTE_WINDOW) {
        const counts = {};
        for (const l of votes) counts[l] = (counts[l] || 0) + 1;
        const [best, n] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
        if (n >= WORD_VOTE_REQUIRED) {
            return {
                committed: best,
                displayed: best,
                state: { votes: [], cooldown: WORD_COMMIT_COOLDOWN, lastCommitted: best },
            };
        }
    }
    return {
        committed: null,
        displayed: voteState.lastCommitted,
        state: { ...voteState, votes },
    };
}
