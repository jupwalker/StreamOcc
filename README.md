# StreamOcc: 4D Gaussian Splatting for Stream Occupancy Forecasting

![Conference](https://img.shields.io/badge/Conference-AAAI%202027-blue)

**Official implementation of StreamOcc, accepted to AAAI 2027 (Main Technical Track).**

## News

- **[2026/12/02]** 🎉 StreamOcc has been accepted to AAAI 2027!

## Introduction

StreamOcc is a camera-based 4D occupancy forecasting and trajectory-planning framework built on MMDetection3D. It represents the future scene as a unified and continuous 4D Gaussian field, enabling flexible temporal sampling and efficient occupancy forecasting.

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

## Acknowledgements

This project is built on [MMDetection3D](https://github.com/open-mmlab/mmdetection3d). We thank the open-source community for their valuable contributions.
