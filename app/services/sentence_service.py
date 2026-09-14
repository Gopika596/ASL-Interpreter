"""Sentence building service.

Manages an in-memory sentence buffer with word-gap, delete, and clear
operations.  Keeps the logic pure (no I/O) so it is trivially testable.
"""
from __future__ import annotations


class SentenceBuilder:
    """Accumulate committed sign labels into a sentence string."""

    def __init__(self):
        self._text: str = ""

    @property
    def text(self) -> str:
        return self._text

    @property
    def sentence(self) -> str:
        """Compatibility alias for the accumulated sentence."""
        return self._text

    def append(self, label: str) -> None:
        """Append a committed label, treating multi-char labels as words."""
        if not label:
            return
        if label in ("THUMBS UP", "I LOVE YOU"):
            self._text += f" [{label}] "
        elif len(label) > 1:
            self._text = self._text.rstrip()
            self._text += (" " if self._text else "") + label + " "
        else:
            self._text += label

    def add_space(self) -> None:
        self._text = self._text.rstrip() + " "

    def delete(self) -> None:
        self._text = self._text[:-1] if self._text else ""

    def clear(self) -> None:
        self._text = ""

    def commit(self, label: str) -> None:
        """Compatibility alias for committing a recognized label."""
        self.append(label)

    def backspace(self) -> None:
        """Compatibility alias for deleting the final character."""
        self.delete()

    def wrap(self, width: int = 46, max_lines: int = 3) -> list[str]:
        """Greedy word-wrap; keeps only the last *max_lines* lines."""
        words, lines, cur = self._text.split(), [], ""
        for word in words:
            if len(cur) + len(word) + 1 > width:
                lines.append(cur)
                cur = word
            else:
                cur = (cur + " " + word).strip()
        if cur:
            lines.append(cur)
        return lines[-max_lines:] if lines else ["(hold a pose to start typing)"]
