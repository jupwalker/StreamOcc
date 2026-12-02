# StreamOcc

StreamOcc is a camera-based 4D occupancy forecasting and trajectory-planning
project built on MMDetection3D. The repository contains the temporal nuScenes
configuration, model implementation, and planning evaluation utilities.

## Getting started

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
