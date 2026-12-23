"""Record one sentence, then speak any text in that voice. All local.

uv run app.py                      -> page at http://127.0.0.1:7860
uv run app.py clip.wav "text"      -> out.wav, no page
"""

import io
import json
import queue
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).parent
SAMPLES = ROOT / "samples"
VOICE = SAMPLES / "voice.wav"
READ_THIS = "I am recording this sentence so that a small model on my laptop can learn how my voice sounds."
MODELS = {
    "qwen-0.6b": {"label": "Qwen3-TTS 0.6B", "note": "Fast. 2 GB.", "repo": "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"},
    "qwen-1.7b": {"label": "Qwen3-TTS 1.7B", "note": "Better voice match. Slower. 3 GB.", "repo": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"},
    "pocket": {"label": "Pocket TTS 100M", "note": "CPU only. Needs a Hugging Face login.", "repo": "kyutai/pocket-tts"},
}
LANGUAGES = ["auto", "english", "chinese", "german", "italian", "portuguese", "spanish", "japanese", "korean", "french", "russian"]
GATED = "Pocket TTS cloning weights are gated. Accept the terms at huggingface.co/kyutai/pocket-tts, then run `uv run hf auth login`."


class Settings(BaseModel):
    model: Literal["qwen-0.6b", "qwen-1.7b", "pocket"] = "qwen-0.6b"
    temperature: float = Field(0.9, ge=0.1, le=1.5)
    top_p: float = Field(1.0, ge=0.1, le=1.0)
    top_k: int = Field(50, ge=1, le=100)
    repetition_penalty: float = Field(1.05, ge=1.0, le=1.5)
    language: Literal[tuple(LANGUAGES)] = "auto"
    use_transcript: bool = True


class SpeakRequest(Settings):
    text: str = Field(min_length=1, max_length=2000)


# ---- models -----------------------------------------------------------------

worker = ThreadPoolExecutor(max_workers=1)  # MLX work stays on one thread
busy = threading.Lock()
loaded = {"id": None, "model": None}  # one model in memory at a time (16 GB machine)


def cache_dir(repo):
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"


def watch_download(repo, emit, stop):
    """Report download progress from the size of the cache folder."""
    from huggingface_hub import HfApi

    try:
        total = sum(f.size or 0 for f in HfApi().model_info(repo, files_metadata=True).siblings)
    except Exception:
        total = 0
    while not stop.wait(1):
        blobs = cache_dir(repo) / "blobs"
        done = sum(f.stat().st_size for f in blobs.glob("*")) if blobs.exists() else 0
        emit("download", done=done, total=max(total, done))


def load(s: Settings, emit):
    model_id = (s.model, s.temperature) if s.model == "pocket" else s.model  # Pocket sets temperature at load
    if loaded["id"] == model_id:
        return loaded["model"]
    loaded.update(id=None, model=None)
    repo, stop = MODELS[s.model]["repo"], threading.Event()
    if not (cache_dir(repo) / "snapshots").exists():
        threading.Thread(target=watch_download, args=(repo, emit, stop), daemon=True).start()
    emit("load")
    try:
        if s.model == "pocket":
            from pocket_tts import TTSModel

            model = TTSModel.load_model(temp=s.temperature)
        else:
            import mlx.core as mx
            from mlx_audio.tts.utils import load_model

            mx.clear_cache()
            model = load_model(repo)
    finally:
        stop.set()
    loaded.update(id=model_id, model=model)
    return model


def speak(s: Settings, text, clip, emit=lambda *a, **k: None):
    """Return (sample_rate, samples) for `text` in the voice of `clip`."""
    m = load(s, emit)
    emit("generate", seconds=0)
    if s.model == "pocket":
        if not m.has_voice_cloning:
            raise RuntimeError(GATED)
        return m.sample_rate, m.generate_audio(m.get_state_for_audio_prompt(str(clip)), text).numpy()
    parts, n = [], 0
    for r in m.generate(
        text=text,
        ref_audio=str(clip),
        # With the transcript the model continues the clip (best match). The transcript must be exact.
        # Without it, only a speaker embedding is used (more stable, less similar).
        ref_text=READ_THIS if s.use_transcript else None,
        temperature=s.temperature,
        top_p=s.top_p,
        top_k=s.top_k,
        repetition_penalty=s.repetition_penalty,
        lang_code=s.language,
        stream=True,
    ):
        parts.append(np.array(r.audio))
        n += len(parts[-1])
        emit("generate", seconds=n / m.sample_rate)
    return m.sample_rate, np.concatenate(parts)


# ---- web --------------------------------------------------------------------

app = FastAPI()


def voice_seconds():
    return round(sf.info(VOICE).duration, 1) if VOICE.exists() else None


@app.get("/")
def page():
    return FileResponse(ROOT / "index.html")


@app.get("/api/config")
def config():
    models = [{"id": k, **v, "downloaded": (cache_dir(v["repo"]) / "snapshots").exists()} for k, v in MODELS.items()]
    return {"sentence": READ_THIS, "models": models, "languages": LANGUAGES, "defaults": Settings().model_dump(), "voice_seconds": voice_seconds()}


@app.post("/api/voice")
async def save_voice(file: UploadFile):
    try:
        audio, sr = sf.read(io.BytesIO(await file.read()), dtype="float32", always_2d=True)
    except Exception:
        raise HTTPException(400, "The recording is not a valid WAV file. Record again.")
    audio = audio.mean(axis=1)
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if peak < 0.02:
        raise HTTPException(400, "The recording is silent. Check the microphone, then record again.")
    loud = np.flatnonzero(np.abs(audio) > 0.05 * peak)  # cut silence at the two ends
    audio = audio[max(loud[0] - sr // 5, 0) : loud[-1] + sr // 3]
    secs = len(audio) / sr
    if secs < 3:
        raise HTTPException(400, f"Only {secs:.1f} s of speech. Read the full sentence and record again.")
    if secs > 15:
        raise HTTPException(400, f"{secs:.0f} s of speech is too long. Read only the sentence and record again.")
    SAMPLES.mkdir(exist_ok=True)
    sf.write(VOICE, audio, sr)
    warning = "The recording is too loud and distorted. Move back from the microphone for a better result." if peak > 0.99 else None
    return {"seconds": round(secs, 1), "warning": warning}


@app.get("/api/audio/{name}")
def audio_file(name: str):
    path = SAMPLES / Path(name).name
    if path.suffix != ".wav" or not path.exists():
        raise HTTPException(404, "No such audio.")
    return FileResponse(path, headers={"Cache-Control": "no-store"})


@app.post("/api/speak")
def api_speak(req: SpeakRequest):
    if not req.text.strip():
        raise HTTPException(400, "Type some text first.")
    if not VOICE.exists():
        raise HTTPException(400, "Record your voice first.")
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "A different request is in progress. Wait until it is complete.")
    events = queue.Queue()

    started = {}

    def emit(stage, **data):
        started.setdefault(stage, time.perf_counter())  # "generate" start excludes the model load
        events.put({"stage": stage, **data})

    def job():
        try:
            sr, audio = speak(req, req.text.strip(), VOICE, emit)
            name = f"out-{uuid.uuid4().hex[:8]}.wav"
            sf.write(SAMPLES / name, audio, sr)
            emit("done", url=f"/api/audio/{name}", seconds=len(audio) / sr, took=time.perf_counter() - started["generate"])
        except Exception as e:
            emit("error", message=str(e) or type(e).__name__)
        finally:
            busy.release()
            events.put(None)

    worker.submit(job)
    return StreamingResponse((json.dumps(e) + "\n" for e in iter(events.get, None)), media_type="application/x-ndjson")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        import uvicorn

        print("Open http://127.0.0.1:7860")
        uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
    else:
        sr, audio = speak(Settings(), sys.argv[2], sys.argv[1])
        sf.write("out.wav", audio, sr)
        print(f"{len(audio) / sr:.1f} s of audio -> out.wav")
