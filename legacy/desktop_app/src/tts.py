"""Offline text-to-speech using pyttsx3, running on a background thread.

Speech runs asynchronously so the camera loop never blocks.
"""
import queue
import threading

import pyttsx3


class Speaker:
    """Queue-based async speaker. Call say(text) from anywhere; it never blocks."""

    def __init__(self, rate=165):
        self.q = queue.Queue()
        self.enabled = True
        self.rate = rate
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _make_engine(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        return engine

    def _loop(self):
        engine = None
        while True:
            text = self.q.get()
            if text is None:
                break
            try:
                if engine is None:
                    engine = self._make_engine()
                engine.say(text)
                engine.runAndWait()
            except Exception:
                # Re-create the engine once if it gets into a bad state
                try:
                    engine = self._make_engine()
                except Exception:
                    pass

    def say(self, text):
        text = (text or "").strip()
        if self.enabled and text:
            self.q.put(text)

    def close(self):
        self.q.put(None)