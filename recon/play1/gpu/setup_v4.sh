#!/bin/bash
# One-time setup for the v4 body-model player (needs approved access to facebook/sam-3d-body-dinov3).
set -e
source /workspace/env.sh
pip install -q roma yacs einops timm pytorch-lightning optree fvcore loguru braceexpand webdataset omegaconf \
    huggingface_hub opencv-python-headless "imageio[ffmpeg]"
[ -d /workspace/sam-3d-body ] || git clone --depth 1 https://github.com/facebookresearch/sam-3d-body.git /workspace/sam-3d-body
if [ ! -f /workspace/ckpt/sam-3d-body-dinov3/model.ckpt ]; then
  echo "Signing in to Hugging Face (paste your read-only token when asked; it is not shown)"
  hf auth whoami >/dev/null 2>&1 || hf auth login
  hf download facebook/sam-3d-body-dinov3 --local-dir /workspace/ckpt/sam-3d-body-dinov3
fi
python -c "import sys; sys.path.insert(0, '/workspace/sam-3d-body'); from sam_3d_body import load_sam_3d_body; print('sam-3d-body import ok')"
ls -la /workspace/ckpt/sam-3d-body-dinov3 /workspace/ckpt/sam-3d-body-dinov3/assets
echo "== setup ok =="
