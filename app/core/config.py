"""Central configuration for the ASL translator project.

All paths are resolved relative to the project root (two levels above
this file: ``app/core/config.py``).  Individual settings can be overridden
through environment variables — copy ``.env.example`` to ``.env`` and edit.
"""
import os


# --------------------------------------------------------------------------- #
# Paths – project root is two levels above this file                          #
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Data directories
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "data"))
RAW_DIR = os.path.join(DATA_DIR, "raw")          # static letter samples (.npy per label)
RAW_SEQ_DIR = os.path.join(DATA_DIR, "raw_seq")  # dynamic word sequences (.npy per word)

# Model / asset directories
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(BASE_DIR, "ml_pipeline", "models"))
MODEL_PATH = os.path.join(MODELS_DIR, "v3_24", "word_model.keras")
LABELS_PATH = os.path.join(MODELS_DIR, "v3_24", "word_labels.json")
WORD_MODEL_PATH = os.path.join(MODELS_DIR, "v3_24", "word_model.keras")
WORD_LABELS_PATH = os.path.join(MODELS_DIR, "v3_24", "word_labels.json")

# V4 two-hand word model (252-dim features, not trained yet)
WORD_MODEL_PATH_V4 = os.path.join(MODELS_DIR, "v4_24", "word_model.keras")
WORD_LABELS_PATH_V4 = os.path.join(MODELS_DIR, "v4_24", "word_labels.json")

# 100-class word model (final100)
WORD_MODEL_PATH_FINAL100 = os.path.join(MODELS_DIR, "final100", "word_model.keras")
WORD_LABELS_PATH_FINAL100 = os.path.join(MODELS_DIR, "final100", "word_labels.json")
# Select which word model to use as the default (for load_word_model)
WORD_MODEL_VERSION = os.environ.get("WORD_MODEL_VERSION", "final100")  # options: "v3_24", "v4_24", "final100"

# MediaPipe hand-landmarker task (lives inside the app package for runtime use)
APP_ML_DIR = os.path.join(BASE_DIR, "app", "ml")
HAND_LANDMARKER_TASK = os.path.join(APP_ML_DIR, "hand_landmarker.task")

# MS-ASL dataset
MSASL_DIR = os.environ.get(
    "MSASL_DIR", os.path.join(BASE_DIR, "ml_pipeline", "datasets", "raw", "MS-ASL")
)
CLIPS_DIR = os.environ.get(
    "MSASL_CLIPS_DIR",
    os.path.join(BASE_DIR, "ml_pipeline", "datasets", "raw", "msasl100", "clips"),
)

# Database
DB_PATH = os.path.join(DATA_DIR, "asl.sqlite")

# Frontend
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

# --------------------------------------------------------------------------- #
# Camera settings                                                              #
# --------------------------------------------------------------------------- #
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
FRAME_WIDTH = int(os.environ.get("FRAME_WIDTH", "1280"))
FRAME_HEIGHT = int(os.environ.get("FRAME_HEIGHT", "720"))

# --------------------------------------------------------------------------- #
# MediaPipe hand detection confidence                                          #
# --------------------------------------------------------------------------- #
MIN_DET_CONF = 0.6
MIN_TRACK_CONF = 0.5

# --------------------------------------------------------------------------- #
# Prediction smoothing (real-time stability)                                   #
# --------------------------------------------------------------------------- #
SMOOTH_WINDOW = 8        # frames considered for voting
COMMIT_VOTES = 6         # votes needed inside the window before committing a letter
COOLDOWN_FRAMES = 12     # frames to wait after a commit (prevents repeats)
CONF_THRESHOLD = 0.80    # softmax confidence needed in MODEL mode

# Data collection
SAMPLES_PER_LABEL = 300

# --------------------------------------------------------------------------- #
# Dynamic word / phrase recognition (sequence models)                           #
# --------------------------------------------------------------------------- #
SEQ_LEN = 30                 # frames per word sample (~1s at 30 fps)
WORD_CONF_THRESHOLD = 0.70   # softmax confidence to accept a word prediction
WORD_SMOOTH_WINDOW = 8       # frames of voting before committing a word
WORD_COMMIT_VOTES = 5        # votes needed inside the window
WORD_COOLDOWN_FRAMES = 25    # frames to wait after committing a word
SEQ_SAMPLES_PER_WORD = 20    # default repetitions recorded per word

# --------------------------------------------------------------------------- #
# Server settings                                                              #
# --------------------------------------------------------------------------- #
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "5000"))
PRODUCTION = os.environ.get("PRODUCTION", "false").lower() == "true"
DEBUG = os.environ.get("DEBUG", "false").lower() == "true"
if PRODUCTION:
    DEBUG = False

# CORS
CORS_ORIGINS = os.environ.get(
    "CORS_ORIGINS", "http://localhost,http://127.0.0.1:5000"
).split(",")