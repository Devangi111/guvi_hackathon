# 1. Use Python 3.9
FROM python:3.11

# 2. Force Unbuffered Logs
ENV PYTHONUNBUFFERED=1

# 3. Set Working Directory
WORKDIR /code

RUN echo "=== FILE STRUCTURE ===" 

# 4. Install FFmpeg
RUN apt-get update && apt-get install -y ffmpeg

# 5. Copy Files
COPY . /code

# --- DEBUGGING STEP ---
# This will print the file list to the BUILD LOGS.
# Look for this in the "Logs" > "Build" tab.
RUN echo "=== FILE STRUCTURE ===" && ls -la /code && echo "======================"

# 6. Install Requirements
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# 7. Permissions
RUN mkdir -p /code/cache
RUN chmod -R 777 /code/cache
ENV TRANSFORMERS_CACHE=/code/cache
ENV HF_HOME=/code/cache
RUN chmod -R 777 /code/final_custom_model

# 8. Start
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]