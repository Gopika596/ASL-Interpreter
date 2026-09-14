"""Pydantic schemas and the canonical ASL sign dictionary.

DICTIONARY is the single source of truth for every sign the recognizer
supports. It seeds the SQLite database on first start and powers the
/api/dictionary endpoint plus the in-app Sign Dictionary panel.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

CATEGORIES = {
    "LETTERS": "Letters",
    "NUMBERS": "Numbers 0-9",
    "MOTION": "Motion signs",
    "TWOHAND": "Two-hand signs",
}

DICTIONARY = [
    {"label": "A", "category": CATEGORIES["LETTERS"], "how": "Closed fist, thumb resting beside it"},
    {"label": "B", "category": CATEGORIES["LETTERS"], "how": "Four fingers up together, thumb across palm"},
    {"label": "C", "category": CATEGORIES["LETTERS"], "how": "Thumb and fingers curve into a C shape"},
    {"label": "D", "category": CATEGORIES["LETTERS"], "how": "Index up; middle tip touches raised thumb"},
    {"label": "E", "category": CATEGORIES["LETTERS"], "how": "Fingertips folded down onto the thumb"},
    {"label": "F", "category": CATEGORIES["LETTERS"], "how": "Thumb+index touching (OK ring), 3 fingers up"},
    {"label": "G", "category": CATEGORIES["LETTERS"], "how": "Index sideways, thumb parallel above it"},
    {"label": "H", "category": CATEGORIES["LETTERS"], "how": "Two fingers together pointing sideways"},
    {"label": "I", "category": CATEGORIES["LETTERS"], "how": "Pinky up, fist closed"},
    {"label": "J", "category": CATEGORIES["LETTERS"], "how": "Pinky up - draw a J in the air"},
    {"label": "K", "category": CATEGORIES["LETTERS"], "how": "Index+middle V, thumb raised between them"},
    {"label": "L", "category": CATEGORIES["LETTERS"], "how": "Index up + thumb out at a right angle"},
    {"label": "M", "category": CATEGORIES["LETTERS"], "how": "Thumb tucked under ring+pinky fingers"},
    {"label": "N", "category": CATEGORIES["LETTERS"], "how": "Thumb tucked under middle+ring fingers"},
    {"label": "O", "category": CATEGORIES["LETTERS"], "how": "Fingertips curve to meet the thumb in a round O"},
    {"label": "P", "category": CATEGORIES["LETTERS"], "how": "K shape pointing downward"},
    {"label": "Q", "category": CATEGORIES["LETTERS"], "how": "Index+thumb pointing down (G flipped)"},
    {"label": "R", "category": CATEGORIES["LETTERS"], "how": "Index and middle crossed over each other"},
    {"label": "S", "category": CATEGORIES["LETTERS"], "how": "Fist, thumb laid across the front of the fingers"},
    {"label": "T", "category": CATEGORIES["LETTERS"], "how": "Thumb tucked between index and middle finger"},
    {"label": "U", "category": CATEGORIES["LETTERS"], "how": "Index+middle up, held together"},
    {"label": "V", "category": CATEGORIES["LETTERS"], "how": "Index+middle up, spread apart"},
    {"label": "W", "category": CATEGORIES["LETTERS"], "how": "Index+middle+ring spread, pinky down"},
    {"label": "X", "category": CATEGORIES["LETTERS"], "how": "Index bent into a hook"},
    {"label": "Y", "category": CATEGORIES["LETTERS"], "how": "Thumb and pinky out, middle fingers folded"},
    {"label": "Z", "category": CATEGORIES["LETTERS"], "how": "Index out - draw a Z in the air"},
    {"label": "0", "category": CATEGORIES["NUMBERS"], "how": "Round O shape"},
    {"label": "1", "category": CATEGORIES["NUMBERS"], "how": "Index up only, others folded into palm"},
    {"label": "2", "category": CATEGORIES["NUMBERS"], "how": "Index+middle up and spread (V)"},
    {"label": "3", "category": CATEGORIES["NUMBERS"], "how": "Thumb, index and middle extended"},
    {"label": "4", "category": CATEGORIES["NUMBERS"], "how": "Four fingers up, thumb held in"},
    {"label": "5", "category": CATEGORIES["NUMBERS"], "how": "All five fingers spread open"},
    {"label": "6", "category": CATEGORIES["NUMBERS"], "how": "Pinky touches thumb, other three up"},
    {"label": "7", "category": CATEGORIES["NUMBERS"], "how": "Ring finger touches thumb, others up"},
    {"label": "8", "category": CATEGORIES["NUMBERS"], "how": "Middle finger touches thumb, others up"},
    {"label": "9", "category": CATEGORIES["NUMBERS"], "how": "Index touches thumb (F shape), others up"},
    {"label": "PLEASE", "category": CATEGORIES["MOTION"], "how": "Open flat palm circles CLOCKWISE on your chest"},
    {"label": "SORRY", "category": CATEGORIES["MOTION"], "how": "Fist/palm circles COUNTER-CLOCKWISE on your chest"},
    {"label": "THANK YOU", "category": CATEGORIES["MOTION"], "how": "Flat hand at chin pushes forward and away"},
    {"label": "HELLO", "category": CATEGORIES["MOTION"], "how": "Flat hand waves side-to-side near your head"},
    {"label": "GOODBYE", "category": CATEGORIES["MOTION"], "how": "Flat hand rocks side-to-side at mid-height"},
    {"label": "YES", "category": CATEGORIES["MOTION"], "how": "Fist nods up and down like a head"},
    {"label": "NO", "category": CATEGORIES["MOTION"], "how": "Index+middle tap the thumb twice"},
    {"label": "NAME", "category": CATEGORIES["TWOHAND"], "how": "Two H-hands tap fingertips together twice"},
    {"label": "FRIEND", "category": CATEGORIES["TWOHAND"], "how": "Hooked index fingers link together and hold"},
    {"label": "HELP", "category": CATEGORIES["TWOHAND"], "how": "Fist rests on flat palm and rises up"},
    {"label": "I LOVE YOU", "category": CATEGORIES["TWOHAND"], "how": "Thumb+index+pinky extended (ILY handshape)"},
    {"label": "THUMBS UP", "category": CATEGORIES["TWOHAND"], "how": "Fist with thumb straight up"},
]

class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: float

class PredictRequest(BaseModel):
    landmarks: list[LandmarkPoint] = Field(..., min_length=21, max_length=21)
    mode: str = "LETTERS"

class PredictResponse(BaseModel):
    label: str | None
    confidence: float
    model_mode: str
    active_mode: str

class WordPredictRequest(BaseModel):
    sequence: list[list[LandmarkPoint]]

class WordPredictResponse(BaseModel):
    label: str | None
    confidence: float
    model_mode: str | None
    words: list[str]

class StatusResponse(BaseModel):
    mode: str
    labels: list[str]
    letter_labels: list[str]
    number_labels: list[str]
    word_mode: str | None
    words: list[str]
    seq_len: int
    conf_threshold: float
    word_conf_threshold: float
    smooth_window: int
    commit_votes: int
    cooldown_frames: int
    word_smooth_window: int
    word_commit_votes: int
    word_cooldown_frames: int

