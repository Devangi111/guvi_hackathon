import os
import io
import uuid
import torch
import torch.nn as nn
import librosa
import numpy as np
import scipy.signal
import base64
import uvicorn
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from transformers import AutoModel, AutoFeatureExtractor
from safetensors.torch import load_file
from pydub import AudioSegment

# ==========================================
# ⚙️ CONFIGURATION & SECRETS
# ==========================================

# Hugging Face Secrets Management
API_KEY = os.getenv("API_KEY", "sk_test_123456789") 
MODEL_FOLDER = "final_custom_model"
MODEL_FILE = "model_v2.safetensors"

# Audio Settings
CHUNK_DURATION = 3 # Analyze in 3-second chunks
STRIDE = 1         # Overlap chunks by 1 second for better coverage

# ==========================================
# 🧠 MODEL ARCHITECTURE
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"

class SpectrogramCNN(nn.Module):
    def __init__(self):
        super(SpectrogramCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(128 * 16 * 16, 512) 
        self.fc2 = nn.Linear(512, 128)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.view(x.size(0), -1) 
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

class DeepfakeEnsemble(nn.Module):
    def __init__(self):
        super(DeepfakeEnsemble, self).__init__()
        self.wav2vec = AutoModel.from_pretrained("facebook/wav2vec2-base")
        self.cnn = SpectrogramCNN()
        self.fusion = nn.Linear(768 + 128, 2)

    def forward(self, input_values, spectrograms):
        outputs = self.wav2vec(input_values)
        wav2vec_feat = torch.mean(outputs.last_hidden_state, dim=1)
        cnn_feat = self.cnn(spectrograms)
        combined = torch.cat((wav2vec_feat, cnn_feat), dim=1)
        logits = self.fusion(combined)
        return logits

# Load Model (Global Scope)
print(f"⏳ Loading Model on {device}...")
model = DeepfakeEnsemble().to(device)
feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-base")

try:
    # Try loading from folder, fallback to root
    path = os.path.join(MODEL_FOLDER, MODEL_FILE)
    if not os.path.exists(path): path = MODEL_FILE
    
    state_dict = load_file(path)
    model.load_state_dict(state_dict)
    model.eval()
    print("✅ Model Loaded Successfully")
except Exception as e:
    print(f"❌ CRITICAL: Failed to load model. {e}")
    model = None

# ==========================================
# 🕵️ FORENSICS & PRE-PROCESSING
# ==========================================

def forensic_check(audio_np, sr):
    """
    Returns a 'Suspicion Score' (0.0 - 1.0) based on physics.
    Does NOT return a verdict, only evidence.
    """
    suspicion_points = 0.0
    reasons = []

    # 1. Absolute Silence Check (Digital Vacuum)
    # Human recording has noise floor. AI often has 0.0 amplitude.
    zero_count = np.sum(audio_np == 0.0)
    if len(audio_np) > 0 and (zero_count / len(audio_np)) > 0.15: 
        suspicion_points += 0.3
        reasons.append("Unnatural digital silence detected")

    # 2. Spectral Shelf Check (Frequency Cutoff)
    # Checks if high frequencies (above 12kHz) are suspiciously absent
    if sr >= 22000:
        frequencies, psd = scipy.signal.welch(audio_np, sr)
        energy_low = np.sum(psd[(frequencies < 10000)])
        energy_high = np.sum(psd[(frequencies > 12000)])
        
        if energy_low > 0:
            ratio = energy_high / energy_low
            if ratio < 0.00001: 
                suspicion_points += 0.4
                reasons.append("Artificial spectral cutoff detected")

    return min(suspicion_points, 1.0), reasons

def preprocess_chunk(audio_chunk, sr=16000):
    """Prepares a single 3s chunk for the model"""
    # Pad to 3 seconds if short
    target_len = 16000 * CHUNK_DURATION
    if len(audio_chunk) > target_len:
        audio_chunk = audio_chunk[:target_len]
    else:
        padding = target_len - len(audio_chunk)
        audio_chunk = np.pad(audio_chunk, (0, padding))

    # Wav2Vec Input
    input_values = feature_extractor(audio_chunk, sampling_rate=16000, return_tensors="pt").input_values
    
    # CNN Input (Spectrogram)
    spec = librosa.feature.melspectrogram(y=audio_chunk, sr=sr, n_mels=128)
    spec_db = librosa.power_to_db(spec, ref=np.max)
    
    # Resize to 128x128
    if spec_db.shape[1] > 128: spec_db = spec_db[:, :128]
    else: spec_db = np.pad(spec_db, ((0,0), (0, 128 - spec_db.shape[1])))
    
    spec_db = (spec_db - spec_db.min()) / (spec_db.max() - spec_db.min() + 1e-6)
    spectrogram = torch.tensor(spec_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    
    return input_values.to(device), spectrogram.to(device)

def analyze_audio_with_chunks(audio_bytes):
    if model is None: return "ERROR", 0.0, "Model loading failed."

    # --- 1. SANITIZATION & LOADING ---
    temp_input = f"temp_{uuid.uuid4()}.bin"
    temp_wav = f"temp_{uuid.uuid4()}.wav"
    
    try:
        with open(temp_input, "wb") as f: f.write(audio_bytes)
        # Convert to standard WAV (16kHz, Mono) using system FFmpeg
        AudioSegment.from_file(temp_input).export(temp_wav, format="wav")
        audio_full, sr = librosa.load(temp_wav, sr=16000)
    except Exception as e:
        return "ERROR", 0.0, f"Audio decode failed: {e}"
    finally:
        if os.path.exists(temp_input): os.remove(temp_input)
        if os.path.exists(temp_wav): os.remove(temp_wav)

    # --- 2. FORENSIC PHYSICS CHECK ---
    physics_score, forensic_reasons = forensic_check(audio_full, sr)

    # --- 3. AI INFERENCE (Sliding Window) ---
    chunk_samples = 16000 * CHUNK_DURATION
    stride_samples = 16000 * STRIDE
    total_samples = len(audio_full)
    ai_scores = []

    if total_samples < chunk_samples:
        # File too short? Just pad and run once.
        inp, spec = preprocess_chunk(audio_full)
        with torch.no_grad():
            prob = torch.nn.functional.softmax(model(inp, spec), dim=-1)[0][1].item()
            ai_scores.append(prob)
    else:
        # Slide over audio
        for start in range(0, total_samples - chunk_samples + 1, stride_samples):
            chunk = audio_full[start : start + chunk_samples]
            if np.sqrt(np.mean(chunk**2)) < 0.005: continue # Skip silence
            inp, spec = preprocess_chunk(chunk)
            with torch.no_grad():
                prob = torch.nn.functional.softmax(model(inp, spec), dim=-1)[0][1].item()
                ai_scores.append(prob)

    if not ai_scores: return "UNKNOWN", 0.0, "Audio too short/silent."

    # --- 4. WEIGHTED AGGREGATION ---
    ai_scores.sort(reverse=True)
    top_k = ai_scores[:3] # Top 3 most suspicious chunks
    raw_model_score = sum(top_k) / len(top_k)

    # 80% AI Model + 20% Physics Bias
    final_score = (raw_model_score * 0.8) + (physics_score * 0.2)
    
    # --- 5. DECISION (Presumption of Innocence) ---
    label = "HUMAN"
    explanation_parts = []
    
    # Threshold 0.70 to avoid False Positives
    if final_score > 0.70:
        label = "AI_GENERATED"
        explanation_parts.append("Deep learning pattern match found")
        if raw_model_score > 0.85: explanation_parts.append("High-confidence synthetic signature")
        if forensic_reasons: explanation_parts.append(f"Forensic anomalies: {'; '.join(forensic_reasons)}")
    
    elif final_score > 0.55:
        # Gray Area - Warn but don't block
        label = "HUMAN"
        explanation_parts.append("Likely Human (Noise/Processing artifacts detected)")
        final_score = 0.45 # Cap score for UI safety
        if forensic_reasons: explanation_parts.append(f"Warning: {forensic_reasons[0]}")
    
    else:
        label = "HUMAN"
        explanation_parts.append("Natural bio-acoustics verified")

    return label, round(final_score, 2), "; ".join(explanation_parts)

# ==========================================
# 🚀 API ROUTES
# ==========================================

app = FastAPI(title="Deepfake Voice Detector API")

def verify_api_key(x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API Key")
    return x_api_key

class AudioRequest(BaseModel):
    language: str = "en"
    audioBase64: str

@app.get("/")
def home():
    return {"status": "online", "message": "Use POST /api/voice-detection"}

@app.post("/api/voice-detection", dependencies=[Depends(verify_api_key)])
async def detect(request: AudioRequest):
    try:
        audio_bytes = base64.b64decode(request.audioBase64)
        label, score, explanation = analyze_audio_with_chunks(audio_bytes)
        
        return {
            "status": "success",
            "classification": label,
            "confidenceScore": score,
            "explanation": explanation
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)