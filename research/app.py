"""Independent Praat/SciPy measurements and SQLite experiment records."""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np
import parselmouth
import soundfile
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from scipy import signal

RATE = 16000
LIMIT = 64 * 1024 * 1024
DURATIONS = {5, 10, 20, 40, 60}
app = FastAPI(title="Vocalis Local Research", version="0.1.0")


def _db():
    path = Path(os.environ.get("VOCALIS_DB", "vocalis-research.sqlite3"))
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, created TEXT NOT NULL, payload TEXT NOT NULL)"
    )
    return connection


def analyze_audio(data: bytes, seconds: int) -> dict:
    if seconds not in DURATIONS:
        raise ValueError("Choose 5, 10, 20, 40, or 60 seconds.")
    if not 16 <= len(data) <= LIMIT:
        raise ValueError("Audio must be between 16 bytes and 64 MiB.")
    with soundfile.SoundFile(BytesIO(data)) as audio:
        rate = audio.samplerate
        if not 8000 <= rate <= 192000 or not 1 <= audio.channels <= 8:
            raise ValueError("Input sample rate or channel count is unsupported.")
        x = audio.read(min(len(audio), rate * seconds), always_2d=True).mean(axis=1)
    if len(x) < rate / 2 or not np.isfinite(x).all():
        raise ValueError("At least 0.5 seconds of finite audio is required.")
    if rate != RATE:
        divisor = int(np.gcd(rate, RATE))
        x = signal.resample_poly(x, RATE // divisor, rate // divisor)
    x -= x.mean()
    sound = parselmouth.Sound(x, RATE)
    pitch = sound.to_pitch(time_step=0.02, pitch_floor=65, pitch_ceiling=500)
    times = pitch.xs()
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0
    formant = sound.to_formant_burg(time_step=0.02, max_number_of_formants=5, maximum_formant=5500)

    def summarize(values):
        values = np.asarray(values)
        good = values[np.isfinite(values) & (values > 0)]
        return {
            "value": float(np.median(good)) if good.size else None,
            "sampleInterval": np.quantile(good, [0.1, 0.9]).tolist() if good.size else None,
            "support": float(good.size / len(times)),
        }

    frequencies, psd = signal.welch(x, fs=RATE, nperseg=1024)
    return {
        "method": "Praat autocorrelation and Burg LPC; SciPy Welch PSD",
        "sampleRate": RATE,
        "duration": len(x) / RATE,
        "f0": summarize(f0),
        "formants": [
            summarize([formant.get_value_at_time(i, t) for t in times[voiced]])
            for i in range(1, 5)
        ],
        "voiced": float(voiced.mean()),
        "welch": {"frequencyHz": frequencies.tolist(), "powerDb": (10 * np.log10(np.maximum(psd, 1e-20))).tolist()},
    }


@app.get("/health")
def health():
    return {"status": "ready", "audioRetention": "none"}


@app.post("/analyze")
async def analyze_route(request: Request, seconds: int = 20):
    from starlette.concurrency import run_in_threadpool

    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > LIMIT:
            raise HTTPException(413, "Audio exceeds 64 MiB.")
        data.extend(chunk)
    try:
        return await run_in_threadpool(analyze_audio, bytes(data), seconds)
    except (ValueError, RuntimeError) as error:
        raise HTTPException(422, str(error)) from error


class Run(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    conditions: dict
    rows: list[dict] = Field(max_length=2000)
    consent: bool
    software_version: str = Field(default="0.1.0", max_length=40)
    seed: int = 2026


@app.post("/runs", status_code=201)
def save_run(run: Run):
    identifier = str(uuid4())
    created = datetime.now(timezone.utc).isoformat()
    try:
        payload = json.dumps(run.model_dump(), allow_nan=False)
    except ValueError as error:
        raise HTTPException(422, "Experiment values must be finite.") from error
    if len(payload.encode()) > 2_000_000:
        raise HTTPException(413, "Record exceeds 2 MB.")
    with closing(_db()) as db, db:
        db.execute("INSERT INTO runs VALUES (?, ?, ?)", (identifier, created, payload))
    return {"id": identifier, "created": created}


@app.get("/runs/{identifier}")
def get_run(identifier: str):
    with closing(_db()) as db:
        row = db.execute("SELECT created, payload FROM runs WHERE id = ?", (identifier,)).fetchone()
    if row is None:
        raise HTTPException(404, "Experiment not found.")
    return {"id": identifier, "created": row[0], **json.loads(row[1])}


@app.delete("/runs/{identifier}")
def delete_run(identifier: str):
    with closing(_db()) as db, db:
        result = db.execute("DELETE FROM runs WHERE id = ?", (identifier,))
        if not result.rowcount:
            raise HTTPException(404, "Experiment not found.")
    return {"deleted": identifier}
