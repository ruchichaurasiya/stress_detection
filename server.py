# --------------------------------------------------------
# Real-time Stress Detection + VOSK Codeword Detection
# --------------------------------------------------------
import asyncio
import numpy as np
import joblib
import sounddevice as sd
import librosa
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn
import datetime
import threading
import webbrowser
import os
import json

# ---------------------------
# VOSK
# ---------------------------
try:
    from vosk import Model, KaldiRecognizer
    VOSK_AVAILABLE = True
except Exception:
    VOSK_AVAILABLE = False

VOSK_MODEL_PATH = "models/vosk-model-small-en-us-0.15"

# --------------------------------------------------------
# FASTAPI
# --------------------------------------------------------
app = FastAPI(title="Real-Time Stress + Codeword Detection")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------------------------
# GLOBALS
# ---------------------------
CODEWORD = None
codeword_lock = asyncio.Lock()
user_location = {"lat": 0.0, "lon": 0.0}

# ---------------------------
# Load Stress Model
# ---------------------------
try:
    model = joblib.load("models/svm_stress_model.joblib")
    print("✅ Model loaded successfully")
except Exception as e:
    print("⚠️ Error loading SVM model:", e)
    model = None

# ---------------------------
# Load VOSK Model
# ---------------------------
vosk_model = None
if VOSK_AVAILABLE and os.path.isdir(VOSK_MODEL_PATH):
    try:
        vosk_model = Model(VOSK_MODEL_PATH)
        print("✅ VOSK model loaded")
    except Exception as e:
        print("⚠️ VOSK model error:", e)
else:
    print("⚠️ VOSK model not found")

# --------------------------------------------------------
# SETUP & DASHBOARD
# --------------------------------------------------------
@app.get("/setup", response_class=HTMLResponse)
def setup_page():
    with open("static/setup.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/set_codeword")
async def set_codeword(data: dict):
    global CODEWORD
    cw = str(data.get("codeword", "")).strip().lower()

    if not cw:
        return JSONResponse({"ok": False, "msg": "empty"}, status_code=400)

    async with codeword_lock:
        CODEWORD = cw

    print("🔐 Codeword set to:", CODEWORD)
    return {"ok": True, "codeword": CODEWORD}

@app.get("/", response_class=HTMLResponse)
async def home():
    if CODEWORD is None:
        with open("static/setup.html", "r", encoding="utf-8") as f:
            return f.read()
    with open("static/dashboard.html", "r", encoding="utf-8") as f:
        return f.read()

# --------------------------------------------------------
# Location Update
# --------------------------------------------------------
@app.post("/update_location")
async def update_location(data: dict):
    try:
        user_location["lat"] = float(data.get("lat"))
        user_location["lon"] = float(data.get("lon"))
    except:
        pass
    return {"status": "ok"}

# --------------------------------------------------------
# WEBSOCKET: STRESS DETECTION  (Fixed JSON Format)
# --------------------------------------------------------
@app.websocket("/ws")
async def stress_ws(ws: WebSocket):
    await ws.accept()
    print("🔗 Stress WebSocket connected")

    try:
        while True:
            duration = 2
            fs = 22050

            audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
            sd.wait()

            try:
                mfcc = librosa.feature.mfcc(y=audio.flatten(), sr=fs, n_mfcc=13)
                mfcc_mean = np.mean(mfcc, axis=1).reshape(1, -1)

                probs = model.predict_proba(mfcc_mean)[0]
                calm_conf, stress_conf = probs

                numeric_label = 1 if stress_conf >= 0.75 else 0

                print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Stress={stress_conf:.2f}")

            except:
                numeric_label = 0
                stress_conf = 0.0

            # 🔥 FIXED — must send "type": "update"
            await ws.send_json({
                "type": "update",
                "label": numeric_label,
                "score": float(stress_conf)
            })

            await asyncio.sleep(5)

    except Exception as e:
        print("⚠️ Stress WS closed:", e)

# --------------------------------------------------------
# WEBSOCKET: CODEWORD DETECTION
# --------------------------------------------------------
@app.websocket("/ws_codeword")
async def codeword_ws(ws: WebSocket):
    await ws.accept()
    print("🔗 Codeword WebSocket connected")

    if vosk_model is None:
        await ws.send_json({"type": "status", "msg": "VOSK model missing"})
        await ws.close()
        return

    async with codeword_lock:
        cw = CODEWORD

    recognizer = KaldiRecognizer(vosk_model, 16000, f'["{cw}"]')

    try:
        while True:
            duration = 2
            fs = 16000

            audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
            sd.wait()

            raw = audio.tobytes()

            res = recognizer.Result() if recognizer.AcceptWaveform(raw) else recognizer.PartialResult()

            j = json.loads(res)
            text = j.get("text", "").strip().lower()

            await ws.send_json({"type": "transcript", "text": text})

            async with codeword_lock:
                cw = CODEWORD

            if cw and cw in text:
                await ws.send_json({
                    "type": "codeword_detected",
                    "codeword": cw,
                    "detected_text": text,
                    "lat": user_location["lat"],
                    "lon": user_location["lon"],
                    "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })

            await asyncio.sleep(0.25)

    except Exception as e:
        print("⚠️ Codeword WS closed:", e)

# --------------------------------------------------------
# AUTO-OPEN SETUP PAGE
# --------------------------------------------------------
def open_setup():
    import time
    time.sleep(1)
    webbrowser.open("http://127.0.0.1:8000/setup")

# --------------------------------------------------------
# RUN SERVER
# --------------------------------------------------------
if __name__ == "__main__":
    threading.Thread(target=open_setup, daemon=True).start()
    print("🚀 Server running on: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
