#!/bin/bash
# Check for the correct transformers directory name
MODEL_DIR="/home/.cache/huggingface/hub/models--facebook--sam3"

if [ -d "$MODEL_DIR" ]; then
    echo "✅ Transformers weights found in cache."
else
    echo "🚀 Downloading SAM 3 (facebook/sam3)..."
    if [ -z "$HF_TOKEN" ]; then
        echo "❌ Error: HF_TOKEN is required to download facebook/sam3."
        exit 1
    fi
    # Initial download trigger
    python3 -c "from transformers import Sam3Model; Sam3Model.from_pretrained('facebook/sam3')"
fi

exec python3 app.py
