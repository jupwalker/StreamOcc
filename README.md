# StreamOcc: 4D Gaussian Splatting for Stream Occupancy Forecasting

![Conference](https://img.shields.io/badge/Conference-AAAI%202027-blue)
[![arXiv](https://img.shields.io/badge/arXiv-2612.05243-b31b1b.svg)](https://arxiv.org/abs/2612.05243)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://jupwalker.github.io/StreamOcc/)

**Official implementation of StreamOcc, accepted to AAAI 2027 (Main Technical Track).**

## News

- **[2026/12/02]** 🎉 StreamOcc has been accepted to AAAI 2027!

## Introduction

StreamOcc is a continuous 4D Gaussian framework for occupancy forecasting and trajectory planning in autonomous driving. It models the entire future scene as a unified 4D Gaussian field, enabling flexible temporal sampling and efficient occupancy forecasting.

This repository contains the temporal nuScenes configuration, model implementation, and planning evaluation utilities.

## Getting Started

- [Installation](docs/install.md)
- [Dataset preparation](docs/prepare_datasets.md)
- [Training and evaluation](docs/getting_started.md)

The baseline configuration is:

```text
configs/streamocc/nuscenes-temporal/streamocc_base_traj.py
```

Train and evaluate it with:

```bash
bash tools/dist_train.sh \
  configs/streamocc/nuscenes-temporal/streamocc_base_traj.py 8

bash tools/dist_test.sh \
  configs/streamocc/nuscenes-temporal/streamocc_base_traj.py \
  ckpts/checkpoint.pth
```

## Citation

If you find StreamOcc useful in your research, please consider citing our paper.

```bibtex
@article{wu2026streamocc,
  title={StreamOcc: 4D Gaussian Splatting for Stream Occupancy Forecasting},
  author={Wu, Ye and Song, Ruiqi and Zeng, Nanxin and Cheng, Junjie and Li, Ximiao and Ai, Yunfeng},
  journal={arXiv preprint arXiv:2612.05243},
  year={2026}
}
```

## Acknowledgements

We sincerely thank the authors of SparseWorld for their excellent work and contributions to the research community.
