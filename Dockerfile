FROM nvidia/cuda:12.2.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV HF_HOME=/home/.cache/huggingface

RUN apt-get update && apt-get install -y \
    python3-pip python3-dev git wget ffmpeg libsm6 libxext6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /home

# 1. Install PyTorch and Transformers (from source)
# Note: We do NOT install the 'sam3' package here to avoid conflicts.
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 && \
    pip3 install --no-cache-dir \
    git+https://github.com/huggingface/transformers.git \
    accelerate flask numpy pillow opencv-python huggingface_hub psutil

COPY app_utils.py .
COPY app.py .
COPY sam3_interface.py .
COPY entrypoint.sh .

RUN chmod +x entrypoint.sh

EXPOSE 5005
ENTRYPOINT ["./entrypoint.sh"]
