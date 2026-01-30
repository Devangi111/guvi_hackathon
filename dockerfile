# 1. Use Python 3.9
FROM python:3.9

# 2. Setup the Hugging Face User (ID 1000)
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

# 3. CRITICAL: Force logs to show immediately (Fixes "No logs" issue)
ENV PYTHONUNBUFFERED=1

# 4. Set Working Directory
WORKDIR /app
RUN echo "=== FILE STRUCTURE ===" && ls -la /code && echo "======================"

# 5. Install FFmpeg (User-level trick: switch to root briefly or install before)
# NOTE: To install ffmpeg, we MUST be root. So we switch, install, then switch back.
USER root
RUN apt-get update && apt-get install -y ffmpeg
USER user

# 6. Copy & Install Requirements
COPY --chown=user ./requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# 7. Copy Application Code & Model
COPY --chown=user . /app


# 8. Start the App
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]