#!/bin/bash
# Auto-Connect: SFT Training Script
# Usage: bash scripts/train_sft.sh [CONFIG]

CONFIG=${1:-"config/hashmesh_pc_h20_ft_encoder_skelton_magic.yaml"}

accelerate launch \
    --config_file ./config/deepspeed_stage2.yaml \
    --num_machines 1 \
    --machine_rank 0 \
    --num_processes 8 \
    --mixed_precision bf16 \
    --main_process_port 20606 \
    train_hashmesh_pc.py \
    --config $CONFIG
