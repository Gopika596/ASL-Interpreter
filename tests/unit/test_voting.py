"""Unit tests for the V4 word voting state machine.

These are a faithful Python port of frontend/js/voting.js. The port exists so
the pytest suite can exercise the state machine without a Node runtime; it is
NOT independent evidence about the shipped module. The Node test
(frontend/js/voting.test.js) is the one that runs the real file.

Any change to voting.js must be mirrored here, or this suite will keep passing
while the browser behaves differently.
"""
import pytest

# Replicate the voting.js constants and logic in Python for testing
WORD_VOTE_WINDOW = 1
WORD_VOTE_REQUIRED = 1
WORD_COMMIT_COOLDOWN = 2


def create_vote_state():
    """Python port of frontend/js/voting.js createVoteState."""
    return {"votes": [], "cooldown": 0, "lastCommitted": None}


def reset_vote_state():
    """Python port of frontend/js/voting.js resetVoteState."""
    return create_vote_state()


def should_reset_after_hand_loss(hands_present, had_hands):
    """Python port of frontend/js/voting.js hand-loss transition helper."""
    return bool(had_hands) and not bool(hands_present)


def vote_word(label, state):
    """Python port of frontend/js/voting.js voteWord."""
    if not label:
        return {"committed": None, "state": state}
    if state["cooldown"] > 0:
        return {"committed": None,
                "state": {**state, "cooldown": state["cooldown"] - 1}}
    if state["lastCommitted"] is not None:
        if label == state["lastCommitted"]:
            # The committed sign is still held; ignoring it is what makes one
            # held sign mean one sentence entry.
            return {"committed": None, "state": state}
        # A different sign was observed, so the hold is over.
        state = {**state, "lastCommitted": None}

    votes = state["votes"] + [label]
    if len(votes) > WORD_VOTE_WINDOW:
        votes.pop(0)

    if len(votes) == WORD_VOTE_WINDOW:
        counts = {}
        for label_ in votes:
            counts[label_] = counts.get(label_, 0) + 1
        best = max(counts, key=counts.get)
        n = counts[best]
        if n >= WORD_VOTE_REQUIRED:
            return {
                "committed": best,
                "state": {"votes": [], "cooldown": WORD_COMMIT_COOLDOWN,
                          "lastCommitted": best},
            }

    return {"committed": None, "state": {**state, "votes": votes}}


def run_held_sign(label, responses):
    """Feed `label` `responses` times and report every commit."""
    state = create_vote_state()
    commits = []
    for i in range(responses):
        result = vote_word(label, state)
        state = result["state"]
        if result["committed"]:
            commits.append({"at": i + 1, "label": result["committed"]})
    return commits, state


# ---------------------------------------------------------------------------
# A. Voting behavior
# ---------------------------------------------------------------------------

class TestVotingBehavior:
    """Tests for vote accumulation and commit."""

    def test_one_accepted_prediction_commits(self):
        """One confidence-gated prediction commits immediately."""
        result = vote_word("HELLO", create_vote_state())
        assert result["committed"] == "HELLO"
        assert result["state"]["votes"] == []
        assert result["state"]["cooldown"] == WORD_COMMIT_COOLDOWN
        assert result["state"]["lastCommitted"] == "HELLO"

    def test_distinct_label_commits_after_cooldown(self):
        """A different accepted label commits after the post-commit cooldown."""
        state = vote_word("HELLO", create_vote_state())["state"]
        state = vote_word("WORLD", state)["state"]
        state = vote_word("WORLD", state)["state"]
        assert vote_word("WORLD", state)["committed"] == "WORLD"

    def test_low_confidence_label_ignored(self):
        """Empty/None label is ignored and never enters the vote buffer."""
        state = {**create_vote_state(), "votes": ["HELLO"]}
        result = vote_word(None, state)
        assert result["committed"] is None
        assert result["state"]["votes"] == ["HELLO"]
        assert result["state"]["cooldown"] == 0

# ---------------------------------------------------------------------------
# B. Cooldown behavior
# ---------------------------------------------------------------------------

class TestVotingCooldown:
    """Tests for post-commit cooldown."""

    def test_commit_sets_cooldown(self):
        """After commit, cooldown is set to WORD_COMMIT_COOLDOWN."""
        result = vote_word("HELLO", create_vote_state())
        assert result["committed"] == "HELLO"
        assert result["state"]["cooldown"] == WORD_COMMIT_COOLDOWN

    def test_cooldown_blocks_votes(self):
        """During cooldown, responses are skipped and counted down."""
        result = vote_word("HELLO", create_vote_state())
        assert result["committed"] == "HELLO"

        result2 = vote_word("HELLO", result["state"])
        assert result2["committed"] is None
        assert result2["state"]["cooldown"] == WORD_COMMIT_COOLDOWN - 1

    def test_cooldown_expires_but_held_label_stays_latched(self):
        """Cooldown alone does not re-arm; the committed label stays latched."""
        state = vote_word("HELLO", create_vote_state())["state"]

        for _ in range(WORD_COMMIT_COOLDOWN):
            state = vote_word("WORLD", state)["state"]

        assert state["cooldown"] == 0
        result = vote_word("HELLO", state)
        assert result["committed"] is None
        assert result["state"]["lastCommitted"] == "HELLO"

    def test_cooldown_prevents_repeated_commits(self):
        """One held sign cannot produce repeated sentence commits."""
        commits, _ = run_held_sign("HELLO", 30)
        assert len(commits) == 1
        assert commits[0]["label"] == "HELLO"


# ---------------------------------------------------------------------------
# C. One held sign cannot produce repeated commits
# ---------------------------------------------------------------------------

class TestSingleSignCommit:
    """Tests that one held sign produces at most one sentence commit."""

    def test_one_held_sign_one_commit(self):
        """A held sign produces exactly one commit over 30 responses.

        30 responses rather than 10: with the old cooldown-only rule the second
        commit landed at response 12, so a 10-response test could not see it.
        """
        commits, _ = run_held_sign("HELLO", 30)
        assert len(commits) == 1
        assert commits[0]["at"] == 1

    def test_one_held_sign_no_repeated_tts(self):
        """After commit, subsequent predictions do not trigger TTS."""
        commits, _ = run_held_sign("HELLO", 30)
        assert len(commits) == 1

    def test_distinct_sign_can_commit_after_a_commit(self):
        """A different sign after a commit still reaches consensus."""
        state = create_vote_state()
        commits = []
        for label, n in (("HELLO", 1), ("WORLD", 10)):
            for _ in range(n):
                result = vote_word(label, state)
                state = result["state"]
                if result["committed"]:
                    commits.append(result["committed"])
        assert commits == ["HELLO", "WORLD"]


# ---------------------------------------------------------------------------
# D. Disconnect/reset behavior
# ---------------------------------------------------------------------------

class TestResetBehavior:
    """Tests for clearWordBuffers equivalent."""

    def test_clear_votes_resets_state(self):
        """reset_vote_state clears buffer, cooldown and latch."""
        fresh = reset_vote_state()
        assert fresh["votes"] == []
        assert fresh["cooldown"] == 0
        assert fresh["lastCommitted"] is None

        result = vote_word("HELLO", fresh)
        assert result["committed"] == "HELLO"
        assert result["state"]["votes"] == []
        assert result["state"]["cooldown"] == WORD_COMMIT_COOLDOWN

    def test_reset_releases_the_latch(self):
        """After a reset, the same label can commit again."""
        commits, _ = run_held_sign("HELLO", 30)
        assert len(commits) == 1

        state = reset_vote_state()
        result = vote_word("HELLO", state)
        assert result["committed"] == "HELLO"

    def test_votes_preserved_after_prediction(self):
        """Votes are NOT cleared after a prediction (only after commit)."""
        state = vote_word("HELLO", create_vote_state())["state"]
        result = vote_word(None, state)
        assert result["committed"] is None
        assert result["state"] == state

    def test_votes_cleared_on_commit(self):
        """Votes ARE cleared when a word is committed."""
        result = vote_word("HELLO", create_vote_state())
        assert result["committed"] == "HELLO"
        assert result["state"]["votes"] == []

    def test_hand_loss_transition_clears_once(self):
        assert should_reset_after_hand_loss(True, False) is False
        assert should_reset_after_hand_loss(False, True) is True
        assert should_reset_after_hand_loss(False, False) is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
