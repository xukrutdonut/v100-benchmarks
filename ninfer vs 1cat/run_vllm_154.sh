#!/usr/bin/env bash
# Arranque de 1Cat-vLLM 1.5.4 con Qwen3.8-35B-A3B-NVFP4 (MoE) en 1× V100 (TP1),
# config de prefill largo probada en Khazad-dum.
# Requiere: imagen 1cat/vllm-v100:1.5.4, modelo en /mnt/data/modelos/1cat-vllm/models, GPU libre.
set -euo pipefail
PORT=8001
docker rm -f vllm-1cat >/dev/null 2>&1 || true
docker run -d --name vllm-1cat --gpus all --ipc=host --ulimit memlock=-1 --network host \
  -v /mnt/data/modelos/1cat-vllm/models:/models:ro \
  -v /mnt/data/modelos/1cat-vllm/cache154:/cache \
  -e VLLM_NO_USAGE_STATS=1 -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 \
  --entrypoint python 1cat/vllm-v100:1.5.4 \
  -m vllm.entrypoints.cli.main serve /models/Qwen3.8-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port "$PORT" --tensor-parallel-size 1 --dtype half --kv-cache-dtype fp8_e4m3 \
  --attention-backend FLASH_ATTN_V100 --max-model-len 65536 --max-num-seqs 4 \
  --max-num-batched-tokens 1024 --gpu-memory-utilization 0.90 --enable-prefix-caching \
  --block-size 2048 --mixed-prefill-step-latency-ms 0 --enable-prompt-tokens-details \
  --served-model-name qwen3.8-35b-a3b-nvfp4 --trust-remote-code \
  --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
echo "Serving :$PORT — probar: curl http://127.0.0.1:${PORT}/v1/models"