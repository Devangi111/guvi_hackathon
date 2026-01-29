# Use Python 3.9
FROM python:3.9

# Set working directory
WORKDIR /code

# Install system dependencies (ffmpeg is REQUIRED for audio)
RUN apt-get update && apt-get install -y ffmpeg

# Copy requirements and install
COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# Copy your model folder FIRST (to cache it)
COPY ./final_custom_model /code/final_custom_model

# Copy the rest of your code
COPY . /code

# Create a writable cache directory for Transformers (Fixes permission errors)
RUN mkdir -p /code/cache && chmod -R 777 /code/cache
ENV TRANSFORMERS_CACHE=/code/cache

# Run the API
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]