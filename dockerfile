# 1. Use Python 3.9
FROM python:3.9

# 2. Install FFmpeg as ROOT (Critical step before switching users)
RUN apt-get update && apt-get install -y ffmpeg

# 3. Setup the Hugging Face User (ID 1000)
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

# 4. Set Working Directory
WORKDIR /app

# 5. Copy & Install Requirements (With correct ownership)
COPY --chown=user ./requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# 6. Copy Application Code & Model (With correct ownership)
# This automatically fixes the "Permission Denied" errors on your model folder
COPY --chown=user . /app

# 7. Start the App
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]