#!/usr/bin/env bash
# Serves GLM-OCR with vLLM in Docker on this machine's GPU, for the pipeline's header reading, table transcription
# and body OCR (GLMOCREngine, --glm-url, default http://localhost:8100/v1). Reads many crops at once: ~7x faster
# than the in-process model on the 1912 test pages.
#
#   src/utils/start_glm_ocr_vllm.sh                  # model/glm-ocr (the fine-tuned checkpoint), port 8100
#   src/utils/start_glm_ocr_vllm.sh path/to/ckpt     # another merged GLM-OCR checkpoint folder
#   docker logs -f glm-ocr-vllm                       # ready when it logs "Application startup complete"
#   docker stop glm-ocr-vllm                          # stop it
#
# Uses 40% of the GPU memory (the model is 2.2 GB, the rest is room to read many crops at once); YOLO and the
# rest of the pipeline use the GPU next to it. Same vLLM version as the structuring server (0.28.0).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CHECKPOINT="$(cd "${1:-$REPO/model/glm-ocr}" && pwd)"
PORT="${GLM_OCR_PORT:-8100}"

docker run -d --rm --name glm-ocr-vllm --gpus all --ipc=host -p "$PORT:8000" \
    -v "$CHECKPOINT:/model:ro" \
    vllm/vllm-openai:v0.28.0 \
    --model /model --served-model-name glm-ocr \
    --gpu-memory-utilization 0.4 --max-model-len 16384 --max-num-seqs 32

echo "GLM-OCR server starting on http://localhost:$PORT/v1 with $CHECKPOINT"
echo "Ready when 'docker logs glm-ocr-vllm' shows 'Application startup complete' (about a minute)."
