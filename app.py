from fastapi import FastAPI
import uvicorn

# --- COMMENTED OUT FOR TESTING ---
# from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
# model = AutoModelForAudioClassification.from_pretrained(...) 

app = FastAPI()

@app.get("/")
def home():
    return {"status": "Online", "message": "Server is running!"}

# Keep this matching your Dockerfile
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)