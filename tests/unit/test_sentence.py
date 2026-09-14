"""Unit tests for the sentence builder and commit logic."""
import pytest

from app.services.sentence_service import SentenceBuilder


def test_append_single_letter():
    sb = SentenceBuilder()
    sb.commit("A")
    assert sb.sentence == "A"


def test_append_word():
    sb = SentenceBuilder()
    sb.commit("HELLO")
    assert sb.sentence == "HELLO "


def test_append_multiple_words():
    sb = SentenceBuilder()
    sb.commit("HELLO")
    sb.commit("WORLD")
    assert sb.sentence == "HELLO WORLD "


def test_append_special_gesture():
    sb = SentenceBuilder()
    sb.commit("THUMBS UP")
    assert "[THUMBS UP]" in sb.sentence
    sb.commit("I LOVE YOU")
    assert "[I LOVE YOU]" in sb.sentence


def test_clear():
    sb = SentenceBuilder()
    sb.commit("HELLO")
    sb.clear()
    assert sb.sentence == ""


def test_backspace():
    sb = SentenceBuilder()
    sb.commit("HELLO")
    sb.backspace()
    assert sb.sentence == "HELLO"


def test_text_property():
    sb = SentenceBuilder()
    sb.commit("HELLO")
    assert sb.text == "HELLO "
