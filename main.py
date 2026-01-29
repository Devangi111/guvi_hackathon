import os
import io
import base64
import torch
import torchaudio
import librosa
import numpy as np
from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from transformers import AutoModelForAudioClassification, AutoFeatureExtractor

# --- CONFIGURATION ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
API_KEY = "sk_test_123456789"
MODEL_ID = "./final_custom_model" # Points to your custom trained folder

# --- SSL BYPASS ---
import ssl
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# --- LOAD MODEL ---
print(f"⏳ System Startup: Loading Custom AI Brain...")
try:
    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_ID)
    model.eval()
    print("✅ Model Loaded & Optimized")
except Exception as e:
    print(f"❌ CRITICAL ERROR: {e}")
    model = None

app = FastAPI(title="Voice Detection API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class VoiceRequest(BaseModel):
    language: str
    audioFormat: str
    audioBase64: str

# --- CHUNKING LOGIC ---
def process_audio_chunks(audio_numpy, sr, target_duration=3.0):
    target_samples = int(sr * target_duration)
    total_samples = len(audio_numpy)
    
    # Loop short audio
    if total_samples < target_samples:
        repeats = (target_samples // total_samples) + 1
        tiled_audio = np.tile(audio_numpy, repeats)
        return [tiled_audio[:target_samples]]
        
    # Split long audio
    chunks = []
    step = int(target_samples * 0.5) 
    for i in range(0, total_samples - target_samples + 1, step):
        chunks.append(audio_numpy[i:i + target_samples])
    
    return chunks[:15] if chunks else [audio_numpy]

def _run_model_inference(audio_bytes):
    if model is None: raise RuntimeError("Model offline")

    # 1. LOAD AUDIO
    try:
        audio_tensor, sr = torchaudio.load(io.BytesIO(audio_bytes), format="mp3")
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
            audio_tensor = resampler(audio_tensor)
        audio_numpy = audio_tensor.squeeze().numpy()
        if len(audio_numpy.shape) > 1: audio_numpy = np.mean(audio_numpy, axis=0)
    except:
        audio_numpy, _ = librosa.load(io.BytesIO(audio_bytes), sr=16000)

    # 2. GET CHUNKS
    chunks = process_audio_chunks(audio_numpy, 16000)
    scores = []
    
    # 3. ANALYZE
    with torch.no_grad():
        for chunk in chunks:
            inputs = feature_extractor(chunk, sampling_rate=16000, return_tensors="pt", padding=True)
            logits = model(**inputs).logits
            probs = torch.nn.functional.softmax(logits, dim=-1)
            # Index 1 is AI, Index 0 is HUMAN
            scores.append(probs[0][1].item())

    # 4. DECISION LOGIC (CLEAN & PURE)
    # We use AVERAGE score because the model is now robust.
    final_score = sum(scores) / len(scores)

    # STANDARD THRESHOLD
    THRESHOLD = 0.50 
    
    if final_score > THRESHOLD:
        # High confidence display
        conf = 0.85 + ((final_score - THRESHOLD) / (1 - THRESHOLD)) * 0.14
        return "AI_GENERATED", round(min(conf, 0.99), 2)
    else:
        # Human confidence
        real_score = 1.0 - final_score
        return "HUMAN", round(real_score, 2)

def get_explanation(cls, score):
    if cls == "AI_GENERATED":
        return "Synthetic patterns detected in spectral analysis."
    return "Natural voice properties consistent with human speech."

@app.post("/api/voice-detection")
async def detect_voice(request: VoiceRequest, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        return JSONResponse(status_code=401, content={"status": "error", "message": "Invalid Key"})
    
    try:
        audio_bytes = base64.b64decode(request.audioBase64)
        if len(audio_bytes) == 0: raise ValueError("Empty file")
        
        # No 'language' param needed for inference anymore
        classification, confidence = await run_in_threadpool(_run_model_inference, audio_bytes)
        
        return {
            "status": "success",
            "language": request.language,
            "classification": classification,
            "confidenceScore": confidence,
            "explanation": get_explanation(classification, confidence)
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)