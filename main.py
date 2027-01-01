
import os
import sys
import tempfile
import threading
import base64
from pathlib import Path
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_DIR = Path(__file__).parent / "mithi-v1-edge"
sys.path.insert(0, str(MODEL_DIR))

torch.set_num_threads(2)

tts_engine = None
inference_lock = threading.Lock()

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

@asynccontextmanager
async def lifespan(app: FastAPI):
    global tts_engine

    if not (MODEL_DIR / "run.py").exists():
        raise RuntimeError("Mithi model files not found")

    from run import Mithi
    tts_engine = Mithi(device="cpu")

    yield
    tts_engine = None


app = FastAPI(
    title="T-Toons Mithi TTS",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    voice: str = "ahana"
    rate: str = "+0%"
    pitch: str = "+0Hz"


@app.get("/")
def home():
    return {
        "status": "online",
        "service": "T-Toons Mithi TTS",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": tts_engine is not None
    }


@app.get("/voices")
def get_voices():
    return [
        {
            "id": key,
            "name": value,
            "language": "bn"
        }
        for key, value in VOICES.items()
    ]


@app.post("/tts")
def generate_tts(data: TTSRequest):

    if tts_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Model is loading"
        )

    voice = data.voice.lower().strip()

    if voice not in VOICES:
        raise HTTPException(
            status_code=400,
            detail="Invalid voice"
        )

    try:
        with inference_lock:

            audio = tts_engine.synthesize(
                data.text.strip(),
                lang="bn",
                voice=voice
            )

            with tempfile.NamedTemporaryFile(
                suffix=".wav",
                delete=False
            ) as temp:
                temp_path = temp.name

            try:
                tts_engine.save(audio, temp_path)

                with open(temp_path, "rb") as f:
                    audio_data = base64.b64encode(
                        f.read()
                    ).decode("ascii")

            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

        return {
            "audio_url": (
                "data:audio/wav;base64," + audio_data
            ),
            "format": "wav",
            "voice": voice,
            "timings": []
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
