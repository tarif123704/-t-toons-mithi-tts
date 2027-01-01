
import os
import sys
import base64
import tempfile
import threading
import logging

from pathlib import Path
from contextlib import asynccontextmanager

import torch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from huggingface_hub import snapshot_download


# =====================================
# CONFIGURATION
# =====================================

APP_NAME = "T-Toons Mithi TTS"
APP_VERSION = "2.1.0"

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "mithi-v1-edge"

# Correct Hugging Face repository name
MODEL_REPO = "Oomni/mithi-v1-edge"

DEVICE = "cpu"
MAX_TEXT_LENGTH = 3000

torch.set_num_threads(2)

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("t-toons-tts")


# =====================================
# GLOBAL VARIABLES
# =====================================

tts_engine = None
inference_lock = threading.Lock()


# =====================================
# VOICES
# =====================================

VOICES = {
    "satvik": "Satvik - Male",
    "anirban": "Anirban - Male",
    "nakul": "Nakul - Male",
    "vasant": "Vasant - Male",
    "siddhant": "Siddhant - Male",
    "charvi": "Charvi - Female",
    "ahana": "Ahana - Female",
    "vaidehi": "Vaidehi - Female",
    "malini": "Malini - Female",
    "jahnavi": "Jahnavi - Female"
}


# =====================================
# MODEL DOWNLOAD
# =====================================

def download_model():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    run_file = MODEL_DIR / "run.py"

    if run_file.exists():
        logger.info("Model already downloaded.")
        return

    logger.info(f"Downloading {MODEL_REPO}")

    try:
        snapshot_download(
            repo_id=MODEL_REPO,
            repo_type="model",
            local_dir=str(MODEL_DIR),
            token=os.getenv("HF_TOKEN") or None
        )

    except Exception as error:
        logger.exception("Hugging Face download failed")
        raise RuntimeError(
            f"Model download failed: {error}"
        ) from error

    if not run_file.exists():
        raise RuntimeError(
            f"Model run.py missing: {run_file}"
        )

    logger.info("Model download completed.")


# =====================================
# LOAD MODEL
# =====================================

def load_model():

    global tts_engine

    download_model()

    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))

    try:
        logger.info("Importing Mithi...")

        from run import Mithi

        logger.info("Loading Mithi on CPU...")

        tts_engine = Mithi(device=DEVICE)

        logger.info("Mithi loaded successfully!")

    except Exception as error:
        logger.exception("Model initialization failed")
        raise RuntimeError(
            f"Mithi initialization failed: {error}"
        ) from error


# =====================================
# APPLICATION LIFESPAN
# =====================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    global tts_engine

    logger.info("Starting T-Toons Mithi TTS")
    logger.info(f"Model repository: {MODEL_REPO}")
    logger.info(f"Model directory: {MODEL_DIR}")

    load_model()

    yield

    logger.info("Shutting down TTS server")

    tts_engine = None


# =====================================
# FASTAPI
# =====================================

app = FastAPI(
    title=APP_NAME,
    description="Bengali AI Text To Speech API",
    version=APP_VERSION,
    lifespan=lifespan
)


# =====================================
# CORS
# =====================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =====================================
# REQUEST MODEL
# =====================================

class TTSRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=MAX_TEXT_LENGTH
    )

    voice: str = "ahana"

    rate: str = "+0%"

    pitch: str = "+0Hz"


# =====================================
# HOME
# =====================================

@app.get("/")
def home():

    return {
        "success": True,
        "status": "online",
        "service": APP_NAME,
        "version": APP_VERSION,
        "language": "Bengali",
        "device": DEVICE,
        "docs": "/docs",
        "health": "/health",
        "voices": "/voices",
        "tts_endpoint": "/tts"
    }


# =====================================
# HEALTH
# =====================================

@app.get("/health")
def health():

    return {
        "status": "ok" if tts_engine else "loading",
        "model_loaded": tts_engine is not None,
        "device": DEVICE
    }


# =====================================
# VOICES
# =====================================

@app.get("/voices")
def get_voices():

    return {
        "success": True,
        "total": len(VOICES),
        "voices": [
            {
                "id": key,
                "name": value,
                "language": "bn"
            }
            for key, value in VOICES.items()
        ]
    }


# =====================================
# TEXT TO SPEECH
# =====================================

@app.post("/tts")
def generate_tts(data: TTSRequest):

    if tts_engine is None:
        raise HTTPException(
            status_code=503,
            detail="TTS model is not loaded"
        )

    text = data.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )

    voice = data.voice.lower().strip()

    if voice not in VOICES:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Invalid voice",
                "available_voices": list(VOICES.keys())
            }
        )

    temp_path = None

    try:

        logger.info(
            f"Generating Bengali speech: {voice}"
        )

        with inference_lock:

            with torch.inference_mode():

                audio = tts_engine.synthesize(
                    text,
                    lang="bn",
                    voice=voice
                )

            with tempfile.NamedTemporaryFile(
                suffix=".wav",
                delete=False
            ) as temp:

                temp_path = temp.name

            tts_engine.save(
                audio,
                temp_path
            )

            with open(temp_path, "rb") as file:

                audio_data = base64.b64encode(
                    file.read()
                ).decode("ascii")

        return {
            "success": True,
            "audio_url": (
                "data:audio/wav;base64," + audio_data
            ),
            "format": "wav",
            "voice": voice,
            "language": "bn",
            "timings": []
        }

    except HTTPException:
        raise

    except Exception as error:

        logger.exception("TTS generation failed")

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning("Temporary file cleanup failed")


# =====================================
# SERVER INFORMATION
# =====================================

@app.get("/info")
def server_info():

    return {
        "service": APP_NAME,
        "version": APP_VERSION,
        "model": MODEL_REPO,
        "device": DEVICE,
        "model_loaded": tts_engine is not None,
        "voices": list(VOICES.keys())
    }
