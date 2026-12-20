FROM python:3.11-slim

# Cài đặt thư viện hệ thống cho VieNeu-TTS (espeak-ng), âm thanh (ffmpeg, libsndfile1) và ONNX/OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    ffmpeg \
    libsndfile1 \
    libgomp1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Tạo user chuẩn UID 1000 theo yêu cầu bảo mật của Hugging Face Spaces
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    HF_HOME="/home/user/.cache/huggingface" \
    NUMBA_CACHE_DIR="/tmp/numba_cache" \
    MPLCONFIGDIR="/tmp/matplotlib" \
    PYTHONUNBUFFERED=1

WORKDIR $HOME/app

# Cài PyTorch bản CPU trước để tránh tải gói CUDA nặng (~2.5GB) và build nhanh trên HF Spaces
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Cài các thư viện phụ thuộc của Backend
COPY --chown=user requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy mã nguồn lõi, checkpoint mô hình và dữ liệu thống kê cụm
COPY --chown=user api_server.py app_demo.py prosody_predictor.py vietnamese_g2p.py ./
COPY --chown=user checkpoints/prosody_predictor_best.pt ./checkpoints/prosody_predictor_best.pt
COPY --chown=user data/processed/prosody_dataset.pt ./data/processed/prosody_dataset.pt
COPY --chown=user frontend ./frontend

RUN mkdir -p demo_outputs

EXPOSE 7860

CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "7860"]

