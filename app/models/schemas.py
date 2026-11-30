"""Pydantic schemas and the canonical ASL sign dictionary.

DICTIONARY is the single source of truth for every sign the recognizer
supports. It seeds the SQLite database on first start and powers the
/api/dictionary endpoint plus the in-app Sign Dictionary panel.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

CATEGORIES = {
    "LETTERS": "Letters",
    "NUMBERS": "Numbers 0-9",
    "WORDS": "Words",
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
    {"label": "AGAIN", "category": CATEGORIES["WORDS"], "how": "Repeat motion - dominant hand arcs over non-dominant hand or moves back and forth"},
    {"label": "BAD", "category": CATEGORIES["WORDS"], "how": "Fingers brush down the chin"},
    {"label": "BATHROOM", "category": CATEGORIES["WORDS"], "how": "T-form shakes side to side"},
    {"label": "BEAUTIFUL", "category": CATEGORIES["WORDS"], "how": "Open hand circles from cheek outward and down"},
    {"label": "BIG", "category": CATEGORIES["WORDS"], "how": "Hands apart, showing large size"},
    {"label": "BIRD", "category": CATEGORIES["WORDS"], "how": "Thumb/index form beak that opens/closes"},
    {"label": "BLACK", "category": CATEGORIES["WORDS"], "how": "Index finger moves across forehead like a stripe"},
    {"label": "BLUE", "category": CATEGORIES["WORDS"], "how": "B-handshape twists at wrist"},
    {"label": "BOOK", "category": CATEGORIES["WORDS"], "how": "Palms open like a book, close together"},
    {"label": "BORED", "category": CATEGORIES["WORDS"], "how": "Index finger hooks under nose and moves down"},
    {"label": "BOY", "category": CATEGORIES["WORDS"], "how": "C-handshape grasps imaginary baseball cap brim"},
    {"label": "BROTHER", "category": CATEGORIES["WORDS"], "how": "L-handshape/thumb moves down from forehead like male + brother modifier"},
    {"label": "BROWN", "category": CATEGORIES["WORDS"], "how": "B-handshape moves down side of face"},
    {"label": "BUT", "category": CATEGORIES["WORDS"], "how": "Index fingers hook and cross then separate"},
    {"label": "COMPUTER", "category": CATEGORIES["WORDS"], "how": "C-handshape moves like typing/computer"},
    {"label": "COUSIN", "category": CATEGORIES["WORDS"], "how": "C-handshape wiggles near temple like family modifier"},
    {"label": "DANCE", "category": CATEGORIES["WORDS"], "how": "Hands move in swaying dance motion"},
    {"label": "DAY", "category": CATEGORIES["WORDS"], "how": "Dominant elbow on non-dominant palm, arm moves up like sun"},
    {"label": "DEAF", "category": CATEGORIES["WORDS"], "how": "Index finger touches ear then mouth"},
    {"label": "DOCTOR", "category": CATEGORIES["WORDS"], "how": "Fingers touch wrist like taking pulse"},
    {"label": "DRAW", "category": CATEGORIES["WORDS"], "how": "Fingers move like drawing pencil"},
    {"label": "DRINK", "category": CATEGORIES["WORDS"], "how": "C-handshape tips to mouth like glass"},
    {"label": "EAT", "category": CATEGORIES["WORDS"], "how": "Fingertips bring imaginary food to mouth"},
    {"label": "ENGLISH", "category": CATEGORIES["WORDS"], "how": "E-handshape moves in small circles"},
    {"label": "FAMILY", "category": CATEGORIES["WORDS"], "how": "F-hands form circle, move together"},
    {"label": "FATHER", "category": CATEGORIES["WORDS"], "how": "5-hand opens then closes to thumb at forehead (male)"},
    {"label": "FINE", "category": CATEGORIES["WORDS"], "how": "Thumb+index touch, others up then move"},
    {"label": "FINISH", "category": CATEGORIES["WORDS"], "how": "Both hands flip down from chest level"},
    {"label": "FISH", "category": CATEGORIES["WORDS"], "how": "Hands move like fish swimming"},
    {"label": "FORGET", "category": CATEGORIES["WORDS"], "how": "Open hand sweeps across forehead then closes"},
    {"label": "FRANCE", "category": CATEGORIES["WORDS"], "how": "F-handshape traces or moves near face"},
    {"label": "GIRL", "category": CATEGORIES["WORDS"], "how": "A-handshape moves down from cheek like girl"},
    {"label": "GO", "category": CATEGORIES["WORDS"], "how": "Index fingers point forward and move ahead"},
    {"label": "GOOD", "category": CATEGORIES["WORDS"], "how": "Flat hand moves from chin down to other flat hand"},
    {"label": "GRANDFATHER", "category": CATEGORIES["WORDS"], "how": "5-hand at forehead moves down twice (male + older)"},
    {"label": "GRANDMOTHER", "category": CATEGORIES["WORDS"], "how": "5-hand at chin moves down twice (female + older)"},
    {"label": "GREEN", "category": CATEGORIES["WORDS"], "how": "G-handshape twists at wrist"},
    {"label": "HAPPY", "category": CATEGORIES["WORDS"], "how": "Flat hands brush up chest twice"},
    {"label": "HEARING", "category": CATEGORIES["WORDS"], "how": "Index finger points to ear and moves"},
    {"label": "HERE", "category": CATEGORIES["WORDS"], "how": "Both index fingers point down and move in small circle"},
    {"label": "HOW", "category": CATEGORIES["WORDS"], "how": "Knuckles rub or hands twist"},
    {"label": "HUNGRY", "category": CATEGORIES["WORDS"], "how": "C-handshape moves down from throat"},
    {"label": "HURT", "category": CATEGORIES["WORDS"], "how": "Index fingers point to each other and twist"},
    {"label": "KNOW", "category": CATEGORIES["WORDS"], "how": "Fingertips touch forehead then move down"},
    {"label": "LEARN", "category": CATEGORIES["WORDS"], "how": "Fingertips take knowledge from palm to head"},
    {"label": "LIKE", "category": CATEGORIES["WORDS"], "how": "Thumb+middle finger pull from chest outward"},
    {"label": "LIVE", "category": CATEGORIES["WORDS"], "how": "L-handshapes move up sides of body"},
    {"label": "LOST", "category": CATEGORIES["WORDS"], "how": "Open hands wave/searching motion"},
    {"label": "MAN", "category": CATEGORIES["WORDS"], "how": "C-handshape moves down from forehead"},
    {"label": "MILK", "category": CATEGORIES["WORDS"], "how": "Squeeze motion like milking"},
    {"label": "MOTHER", "category": CATEGORIES["WORDS"], "how": "5-hand at chin (female)"},
    {"label": "NEED", "category": CATEGORIES["WORDS"], "how": "X-handshape bends down repeatedly"},
    {"label": "NICE", "category": CATEGORIES["WORDS"], "how": "Flat hands brush past each other"},
    {"label": "NIGHT", "category": CATEGORIES["WORDS"], "how": "Dominant hand drops over non-dominant arm like sun setting"},
    {"label": "NOTHING", "category": CATEGORIES["WORDS"], "how": "Fingers brush palm off or open hands move apart"},
    {"label": "NOW", "category": CATEGORIES["WORDS"], "how": "Y-hands drop down quickly"},
    {"label": "NURSE", "category": CATEGORIES["WORDS"], "how": "N-handshapes tap wrist twice"},
    {"label": "ORANGE", "category": CATEGORIES["WORDS"], "how": "Squeeze/claw motion near mouth"},
    {"label": "PAPER", "category": CATEGORIES["WORDS"], "how": "Flat hands slide apart like paper"},
    {"label": "PENCIL", "category": CATEGORIES["WORDS"], "how": "Index/thumb pinch and move like writing"},
    {"label": "PINK", "category": CATEGORIES["WORDS"], "how": "P-handshape twists at wrist"},
    {"label": "PLAY", "category": CATEGORIES["WORDS"], "how": "Y-hands shake side to side"},
    {"label": "READ", "category": CATEGORIES["WORDS"], "how": "V-hands move across palm like reading"},
    {"label": "RED", "category": CATEGORIES["WORDS"], "how": "Index finger drags down lips"},
    {"label": "RIGHT", "category": CATEGORIES["WORDS"], "how": "R-handshape or point to right side"},
    {"label": "SAD", "category": CATEGORIES["WORDS"], "how": "Hands slide down face"},
    {"label": "SAME", "category": CATEGORIES["WORDS"], "how": "Y-hands or index fingers tap together"},
    {"label": "SCHOOL", "category": CATEGORIES["WORDS"], "how": "Hands clap twice like school bell"},
    {"label": "SICK", "category": CATEGORIES["WORDS"], "how": "Middle finger touches forehead, other hand to stomach"},
    {"label": "SIGN", "category": CATEGORIES["WORDS"], "how": "Index fingers move alternately like signing"},
    {"label": "SISTER", "category": CATEGORIES["WORDS"], "how": "L-handshape at chin moves down like female + sister"},
    {"label": "SIT", "category": CATEGORIES["WORDS"], "how": "H-hands bend like sitting"},
    {"label": "SPRING", "category": CATEGORIES["WORDS"], "how": "Hands open upward like plants growing"},
    {"label": "STUDENT", "category": CATEGORIES["WORDS"], "how": "Learn motion modified to student"},
    {"label": "TABLE", "category": CATEGORIES["WORDS"], "how": "Flat hands form table surface"},
    {"label": "TEACHER", "category": CATEGORIES["WORDS"], "how": "Teach motion from hand to other"},
    {"label": "THANKS", "category": CATEGORIES["WORDS"], "how": "Flat hand at chin pushes forward and away"},
    {"label": "TIRED", "category": CATEGORIES["WORDS"], "how": "Bent hands drop from shoulders"},
    {"label": "UNDERSTAND", "category": CATEGORIES["WORDS"], "how": "Fist flicks up near temple"},
    {"label": "WALK", "category": CATEGORIES["WORDS"], "how": "Index/middle fingers walk across palm"},
    {"label": "WANT", "category": CATEGORIES["WORDS"], "how": "Claw hands pull toward body"},
    {"label": "WATER", "category": CATEGORIES["WORDS"], "how": "W-handshape taps chin"},
    {"label": "WHAT", "category": CATEGORIES["WORDS"], "how": "Hands move side to side questioningly"},
    {"label": "WHEN", "category": CATEGORIES["WORDS"], "how": "Index fingers circle then point"},
    {"label": "WHERE", "category": CATEGORIES["WORDS"], "how": "Index finger wiggles side to side"},
    {"label": "WHITE", "category": CATEGORIES["WORDS"], "how": "Flat hand moves across chest like white"},
    {"label": "WHO", "category": CATEGORIES["WORDS"], "how": "Index finger circles near lips then points"},
    {"label": "WOMAN", "category": CATEGORIES["WORDS"], "how": "Open hand moves down from cheek like female"},
    {"label": "WORK", "category": CATEGORIES["WORDS"], "how": "S-hands tap wrists together"},
    {"label": "WRITE", "category": CATEGORIES["WORDS"], "how": "Fingers move like writing on palm"},
    {"label": "YELLOW", "category": CATEGORIES["WORDS"], "how": "Y-handshape twists at wrist"},
    {"label": "YOU", "category": CATEGORIES["WORDS"], "how": "Index finger points to person"},
    {"label": "FRIEND", "category": CATEGORIES["WORDS"], "how": "Hooked index fingers link together and hold"},
    {"label": "HELLO", "category": CATEGORIES["WORDS"], "how": "Flat hand waves side-to-side near your head"},
    {"label": "HELP", "category": CATEGORIES["WORDS"], "how": "Fist rests on flat palm and rises up"},
    {"label": "NAME", "category": CATEGORIES["WORDS"], "how": "Two H-hands tap fingertips together twice"},
    {"label": "NO", "category": CATEGORIES["WORDS"], "how": "Index+middle tap the thumb twice"},
    {"label": "PLEASE", "category": CATEGORIES["WORDS"], "how": "Open flat palm circles CLOCKWISE on your chest"},
    {"label": "SORRY", "category": CATEGORIES["WORDS"], "how": "Fist/palm circles COUNTER-CLOCKWISE on your chest"},
    {"label": "YES", "category": CATEGORIES["WORDS"], "how": "Fist nods up and down like a head"},
]

class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: float

class PredictRequest(BaseModel):
    landmarks: list[LandmarkPoint] = Field(..., min_length=21, max_length=21)
    mode: Literal["LETTERS", "NUMBERS"] = Field(default="LETTERS")

    @field_validator("mode", mode="before")
    @classmethod
    def _normalise_mode(cls, v):
        """Accept the lower/mixed-case values clients have always sent.

        The WebSocket path normalises with .upper() before use, so rejecting
        "letters" here would make the HTTP endpoint stricter than the socket
        one and 422 a payload that previously worked.
        """
        return v.strip().upper() if isinstance(v, str) else v


class PredictResponse(BaseModel):
    label: str | None
    confidence: float
    model_mode: str
    active_mode: str

class WordPredictRequest(BaseModel):
    sequence: list[list[LandmarkPoint]]
    mode: Literal["LETTERS", "NUMBERS"] = Field(default="LETTERS")

    _normalise_mode = field_validator("mode", mode="before")(
        PredictRequest._normalise_mode.__func__
    )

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

