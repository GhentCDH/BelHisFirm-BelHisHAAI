#!/usr/bin/env bash
# Serves GLM-OCR with vLLM in Docker on this machine's GPU, for the pipeline's header reading, table transcription
# and body OCR (GLMOCREngine, --glm-url, default http://localhost:8100/v1). Reads many crops at once: ~7x faster
# than the in-process model on the 1912 test pages.
#
#   src/utils/start_glm_ocr_vllm.sh                  # GhentCDH/GLM-BelHisFirm-OCR-Tabular from the Hugging Face Hub, port 8100
#   src/utils/start_glm_ocr_vllm.sh owner/name       # another GLM-OCR model on the Hub
#   src/utils/start_glm_ocr_vllm.sh path/to/ckpt     # a local merged GLM-OCR checkpoint folder
#   docker logs -f glm-ocr-vllm                       # ready when it logs "Application startup complete"
#   docker stop glm-ocr-vllm                          # stop it
#
# A Hub model is downloaded into this machine's Hugging Face cache (mounted into the container), so only the first
# start downloads it (2.2 GB). The default is the same as the pipeline's (DEFAULT_MODEL_ID in src/belhisapp/glm_checkpoint.py).
#
# Uses 40% of the GPU memory (the model is 2.2 GB, the rest is room to read many crops at once); YOLO and the
# rest of the pipeline use the GPU next to it. Same vLLM version as the structuring server (0.28.0).
set -euo pipefail
MODEL="${1:-GhentCDH/GLM-BelHisFirm-OCR-Tabular}"
PORT="${GLM_OCR_PORT:-8100}"

if [ -d "$MODEL" ]; then
    MODEL="$(cd "$MODEL" && pwd)"
    VOLUME=(-v "$MODEL:/model:ro")
    SERVE=/model
else
    HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
    mkdir -p "$HF_CACHE"
    VOLUME=(-v "$HF_CACHE:/root/.cache/huggingface")
    SERVE="$MODEL"
fi

docker run -d --rm --name glm-ocr-vllm --gpus all --ipc=host -p "$PORT:8000" \
    "${VOLUME[@]}" ${HF_TOKEN:+-e HF_TOKEN} \
    vllm/vllm-openai:v0.28.0 \
    --model "$SERVE" --served-model-name glm-ocr \
    --gpu-memory-utilization 0.4 --max-model-len 16384 --max-num-seqs 32

echo "GLM-OCR server starting on http://localhost:$PORT/v1 with $MODEL"
echo "Ready when 'docker logs glm-ocr-vllm' shows 'Application startup complete' (about a minute, longer on the first download)."
