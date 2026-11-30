/**
 * Unit tests for frontend/js/voting.js
 *
 * Run with: node voting.test.js
 * (Requires Node.js with ES module support, or use a test runner)
 */

import * as voting from "./voting.js";
const { voteWord, createVoteState, resetVoteState, WORD_VOTE_WINDOW,
    WORD_VOTE_REQUIRED, WORD_COMMIT_COOLDOWN } = voting;

let passed = 0;
let failed = 0;

function assert(condition, message) {
    if (condition) {
        passed++;
    } else {
        failed++;
        console.error(`FAIL: ${message}`);
    }
}

function deepEqual(a, b) {
    return JSON.stringify(a) === JSON.stringify(b);
}

/** Drive the machine for a fixed label and report every commit. */
function runHeldSign(label, responses) {
    let vote = createVoteState();
    const commits = [];
    for (let i = 0; i < responses; i++) {
        const r = voteWord(label, vote);
        vote = r.state;
        if (r.committed) commits.push({ at: i + 1, label: r.committed });
    }
    return { commits, vote };
}

/** A fresh state carrying a specific vote buffer, for window-shape tests. */
function withVotes(votes) {
    return { ...createVoteState(), votes };
}

// Validation-selected FINAL100 display config: confidence is calibrated on
// the backend; each accepted full-sequence response commits immediately.
assert(WORD_VOTE_WINDOW === 1, "selected display window is one accepted response");
assert(WORD_VOTE_REQUIRED === 1, "selected display requires one accepted response");
assert(voting.shouldResetAfterHandLoss?.(true, false) === false,
    "hand presence does not reset the active vote");
assert(voting.shouldResetAfterHandLoss?.(false, true) === true,
    "transition to no hands clears stale word presentation");
assert(voting.shouldResetAfterHandLoss?.(false, false) === false,
    "continued no-hand frames do not repeat hand-loss reset");

// ---------------------------------------------------------------------------
// A. Voting behavior
// ---------------------------------------------------------------------------

console.log("--- Voting Behavior ---");

{
    const r = voteWord("HELLO", createVoteState());
    assert(r.committed === "HELLO", "One accepted response commits immediately");
    assert(r.displayed === "HELLO", "Accepted word is immediately displayed");
    assert(deepEqual(r.state.votes, []), "Votes clear on commit");
    assert(r.state.cooldown === WORD_COMMIT_COOLDOWN, "Commit starts cooldown");
    assert(r.state.lastCommitted === "HELLO", "Commit latches held sign");
}

{
    const r = voteWord("WORLD", withVotes(["HELLO"]));
    assert(r.committed === "WORLD", "A distinct accepted response commits immediately");
    assert(r.displayed === "WORLD", "Latest accepted word is displayed");
}

{
    const r = voteWord(null, withVotes(["HELLO"]));
    assert(r.committed === null, "Null response never commits");
    assert(r.displayed === null, "Low-confidence response clears the live word display");
    assert(deepEqual(r.state.votes, ["HELLO"]), "Null response leaves state unchanged");
}

{
    const accepted = voteWord("HELLO", createVoteState());
    const rejected = voteWord(null, accepted.state);
    assert(rejected.committed === null, "Low-confidence response after acceptance never commits");
    assert(rejected.displayed === null, "Low-confidence response hides the prior accepted live word");
    assert(rejected.state.lastCommitted === "HELLO", "Held-sign latch remains to prevent a duplicate commit");
}

{
    const votes = ["HELLO", "WORLD", "GOODBYE", "HELLO", "WORLD"];
    const r = voteWord("GOODBYE", withVotes(votes));
    assert(r.committed === null, "Different labels never commit");
}

// ---------------------------------------------------------------------------
// B. Cooldown behavior
// ---------------------------------------------------------------------------

console.log("--- Cooldown Behavior ---");

{
    const { commits, vote } = runHeldSign("HELLO", 1);
    assert(commits.length === 1, "Commit triggers cooldown");
    assert(vote.cooldown === WORD_COMMIT_COOLDOWN, "Cooldown = 2");
}

{
    const { vote: after } = runHeldSign("HELLO", 1);
    const r = voteWord("HELLO", after);
    assert(r.committed === null, "Cooldown blocks votes");
    assert(r.displayed === "HELLO", "Accepted held sign remains visible during cooldown");
    assert(r.state.cooldown === WORD_COMMIT_COOLDOWN - 1, "Cooldown decremented");
}

{
    // Cooldown expires, but the committed label is still held so the latch
    // keeps suppressing it instead of letting the window refill.
    const { vote: after } = runHeldSign("HELLO", 1);
    let vote = after;
    for (let i = 0; i < WORD_COMMIT_COOLDOWN; i++) {
        vote = voteWord("WORLD", vote).state;
    }
    assert(vote.cooldown === 0, "Cooldown expired");
    const r = voteWord("HELLO", vote);
    assert(r.committed === null, "Held label does not re-commit after cooldown");
    assert(r.displayed === "HELLO", "Accepted held label remains visible without a duplicate commit");
    assert(r.state.lastCommitted === "HELLO", "Latch retained while sign held");
}

// ---------------------------------------------------------------------------
// C. One held sign = one commit (regression: this failed at 12 responses)
// ---------------------------------------------------------------------------

console.log("--- Single Sign Commit ---");

{
    const { commits } = runHeldSign("HELLO", 30);
    assert(commits.length === 1, "One held sign produces exactly one commit over 30 responses");
    assert(commits[0].label === "HELLO", "Commit is the correct word");
    assert(commits[0].at === 1, "Commit lands on the first accepted response");
}

{
    // A different sign after a commit must be able to commit again: the latch
    // releases as soon as another label is observed.
    let vote = createVoteState();
    let commits = [];
    const feed = (label, n) => {
        for (let i = 0; i < n; i++) {
            const r = voteWord(label, vote);
            vote = r.state;
            if (r.committed) commits.push(r.committed);
        }
    };
    feed("HELLO", 1);
    feed("WORLD", 10);
    assert(deepEqual(commits, ["HELLO", "WORLD"]), "A second distinct sign commits too");
}

{
    const fresh = resetVoteState();
    assert(fresh.lastCommitted === null, "resetVoteState clears the latch");
    assert(deepEqual(fresh.votes, []), "resetVoteState clears the buffer");
    assert(fresh.cooldown === 0, "resetVoteState clears the cooldown");
}

// ---------------------------------------------------------------------------
// D. Constants
// ---------------------------------------------------------------------------

console.log("--- Constants ---");

assert(WORD_VOTE_WINDOW === 1, "WORD_VOTE_WINDOW = 1");
assert(WORD_VOTE_REQUIRED === 1, "WORD_VOTE_REQUIRED = 1");
assert(WORD_COMMIT_COOLDOWN === 2, "WORD_COMMIT_COOLDOWN = 2");

// ---------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------

console.log(`\nResults: ${passed} passed, ${failed} failed`);
if (failed > 0) {
    process.exit(1);
}
