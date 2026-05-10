# Auto-Connect

<p align="center">
  <a href="https://arxiv.org/abs/2506.11430"><img src="https://img.shields.io/badge/arXiv-2506.11430-b31b1b.svg" alt="arXiv"></a>
  <a href="https://autoconnectrig.github.io/"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
</p>

Official implementation of **Auto-Connect: Connectivity-Preserving RigFormer with Direct Preference Optimization**.

Auto-Connect is an autoregressive transformer for automatic 3D character rigging. Given a 3D mesh point cloud, it predicts a hierarchical skeleton (joint positions + connectivity) via two-stage training: SFT then DPO.

## Installation

```bash
conda env create -f environment.yml
conda activate HSN-rig
```

The point cloud encoder uses [Michelangelo](https://github.com/NeuralCarver/Michelangelo). Download `shapevae-1024.ckpt` and place it in `miche/checkpoints/`.

## Data

Organize training data as:

```
data_root/
├── obj_remesh/          # Remeshed OBJ files
└── rig_info_remesh/     # Skeleton annotation .txt files
```

## Training

### Stage 1: SFT

```bash
bash scripts/train_sft.sh
```

### Stage 2: DPO

```bash
bash scripts/train_dpo.sh
```

## Inference

```bash
bash scripts/infer.sh \
    --config config/hashmesh_pc_h20_ft_encoder_skelton_magic.yaml \
    --model_path <PATH_TO_CHECKPOINT> \
    --output_path <OUTPUT_DIR> \
    --temperature 0.5
```

## Citation

```bibtex
@article{guo2025autoconnect,
  title={Auto-Connect: Connectivity-Preserving RigFormer with Direct Preference Optimization},
  author={Guo, Jingfeng and Liu, Jian and Chen, Jinnan and Mao, Shiwei and Hu, Changrong and Jiang, Puhua and Yu, Junlin and Xu, Jing and Liu, Qi and Xu, Lixin and Chen, Zhuo and Guo, Chunchao},
  journal={arXiv preprint arXiv:2506.11430},
  year={2025}
}
```

## Acknowledgements

- [Michelangelo](https://github.com/NeuralCarver/Michelangelo)
- [x-transformers](https://github.com/lucidrains/x-transformers)
- [DeepSpeed](https://github.com/microsoft/DeepSpeed)
- [MagicArticulate](https://github.com/MagicArticulate)

## License

[MIT License](LICENSE)
