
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


# ==========================================
# T-TOONS MITHI TTS CONFIGURATION
# ==========================================

APP_NAME = "T-Toons Mithi TTS"
APP_VERSION = "1.1.0"

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "mithi-v1-edge"

DEVICE = "cpu"

torch.set_num_threads(2)

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("t-toons-tts")


# ==========================================
# GLOBAL VARIABLES
# ==========================================

tts_engine = None

inference_lock = threading.Lock()


# ==========================================
# VOICE LIST
# ==========================================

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


# ==========================================
# MODEL LOADING
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    global tts_engine

    logger.info("Starting T-Toons Mithi TTS...")

    logger.info(f"Base directory: {BASE_DIR}")
    logger.info(f"Model directory: {MODEL_DIR}")

    # Check model directory

    if not MODEL_DIR.exists():

        raise RuntimeError(
            f"Model directory not found: {MODEL_DIR}"
        )

    # Check run.py

    run_file = MODEL_DIR / "run.py"

    if not run_file.exists():

        files = [
            str(file.relative_to(MODEL_DIR))
            for file in MODEL_DIR.rglob("*")
            if file.is_file()
        ]

        logger.error(f"Available model files: {files}")

        raise RuntimeError(
            f"Mithi run.py not found: {run_file}"
        )

    # Add model directory to Python path

    sys.path.insert(0, str(MODEL_DIR))

    try:

        logger.info("Importing Mithi engine...")

        from run import Mithi

        logger.info("Loading Mithi model on CPU...")

        tts_engine = Mithi(device=DEVICE)

        logger.info("Mithi model loaded successfully!")

    except Exception as error:

        logger.exception("Model loading failed")

        raise RuntimeError(
            f"Mithi model loading failed: {error}"
        )

    yield

    logger.info("Shutting down TTS engine...")

    tts_engine = None


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title=APP_NAME,
    description="Bengali AI Text To Speech API for T-Toons",
    version=APP_VERSION,
    lifespan=lifespan
)


# ==========================================
# CORS
# ==========================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=["*"],

    allow_credentials=False,

    allow_methods=["*"],

    allow_headers=["*"]
)


# ==========================================
# REQUEST MODEL
# ==========================================

class TTSRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=3000
    )

    voice: str = Field(
        default="ahana"
    )

    rate: str = Field(
        default="+0%"
    )

    pitch: str = Field(
        default="+0Hz"
    )


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():

    return {
        "status": "online",

        "service": APP_NAME,

        "version": APP_VERSION,

        "device": DEVICE,

        "docs": "/docs",

        "health": "/health",

        "voices": "/voices"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "ok" if tts_engine else "loading",

        "model_loaded": tts_engine is not None,

        "device": DEVICE
    }


# ==========================================
# AVAILABLE VOICES
# ==========================================

@app.get("/voices")
def get_voices():

    return {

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


# ==========================================
# TEXT TO SPEECH
# ==========================================

@app.post("/tts")
def generate_tts(data: TTSRequest):

    global tts_engine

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
            f"Generating Bengali speech | Voice: {voice}"
        )

        with inference_lock:

            # Generate speech

            audio = tts_engine.synthesize(
                text,
                lang="bn",
                voice=voice
            )

            # Temporary WAV file

            with tempfile.NamedTemporaryFile(
                suffix=".wav",
                delete=False
            ) as temp:

                temp_path = temp.name

            # Save audio

            tts_engine.save(
                audio,
                temp_path
            )

            # Read audio

            with open(temp_path, "rb") as file:

                audio_data = base64.b64encode(
                    file.read()
                ).decode("ascii")

        logger.info("Speech generated successfully")

        return {

            "success": True,

            "audio_url": (
                "data:audio/wav;base64,"
                + audio_data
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

        # Delete temporary audio file

        if temp_path and os.path.exists(temp_path):

            try:

                os.remove(temp_path)

            except OSError:

                logger.warning(
                    "Temporary file cleanup failed"
                )


# ==========================================
# SERVER INFORMATION
# ==========================================

@app.get("/info")
def server_info():

    return {

        "name": APP_NAME,

        "version": APP_VERSION,

        "language": "Bengali",

        "device": DEVICE,

        "voices": list(VOICES.keys()),

        "model_directory": str(MODEL_DIR),

        "model_loaded": tts_engine is not None

    }
