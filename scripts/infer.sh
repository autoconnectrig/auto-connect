#!/bin/bash
# Auto-Connect: Inference Script
# Usage: bash scripts/infer.sh --model_path <CKPT> --output_path <OUTPUT> [OPTIONS]
#
# Example:
#   bash scripts/infer.sh \
#     --config config/hashmesh_pc_h20_ft_encoder_skelton_magic.yaml \
#     --model_path checkpoints/mesh-transformer.ckpt.best.pt \
#     --output_path output/results \
#     --temperature 0.5

NUM_GPUS=${NUM_GPUS:-8}
PORT=${PORT:-20381}

accelerate launch \
    --num_machines 1 \
    --num_processes $NUM_GPUS \
    --mixed_precision fp16 \
    --main_process_port $PORT \
    hash_infer_pc.py \
    "$@"
