# Prepare the nuScenes dataset

1. Obtain the nuScenes v1.0 full dataset and maps from the official
   nuScenes release.
2. Download the nuScenes lidar segmentation annotations.
3. Obtain the `gts` occupancy labels from the official Occ3D-nuScenes
   release.
4. Prepare the nuScenes metadata, temporal occupancy metadata, AD-MLP
   metadata, and a compatible pretrained checkpoint.

Organize the files as follows:

```text
streamocc/
├── mmdet3d/
├── tools/
├── configs/
├── ckpts/
│   ├── checkpoint.pth
│   └── cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth
├── data/
│   └── nuscenes/
│       ├── gts/
│       ├── maps/
│       ├── samples/
│       ├── sweeps/
│       ├── v1.0-trainval/
│       ├── bevdetv2-nuscenes_infos_val.pkl
│       └── bevdetv2-nuscenes_infos_train.pkl
├── occworld/
│   ├── nuscenes_infos_train_temporal_v3_scene.pkl
│   └── nuscenes_infos_val_temporal_v3_scene.pkl
└── admlp/
    └── stp3_val/
        ├── data_nuscene.pkl
        ├── filter_token.pkl
        ├── stp3_occupancy.pkl
        └── stp3_traj_gt.pkl
```

Both checkpoint files must be placed inside the `ckpts/` directory:

```text
ckpts/checkpoint.pth
ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth
```

The first file is the trained StreamOcc checkpoint used for evaluation. The
second file contains the pretrained ResNet-50 backbone weights loaded by the
training configuration.

## Metadata preparation

The metadata files are not included in the supplementary archive.

### nuScenes information files

Generate the nuScenes information files from the repository root:

```bash
python tools/create_data_bevdet.py
```

This command generates:

```text
data/nuscenes/
├── bevdetv2-nuscenes_infos_train.pkl
└── bevdetv2-nuscenes_infos_val.pkl
```

### Temporal metadata

The following temporal metadata files follow the format released with
OccWorld and must be obtained from the official OccWorld release:

```text
occworld/
├── nuscenes_infos_train_temporal_v3_scene.pkl
└── nuscenes_infos_val_temporal_v3_scene.pkl
```

### Planning metadata

The following files must be obtained from the official AD-MLP release:

```text
admlp/
└── stp3_val/
    ├── data_nuscene.pkl
    ├── filter_token.pkl
    ├── stp3_occupancy.pkl
    └── stp3_traj_gt.pkl
```

`data_nuscene.pkl` is required during model training and evaluation. The
other three files are required for offline planning-metric evaluation.

Create the planning-evaluation link from the repository root:

```bash
ln -s ../../../admlp/stp3_val AD-MLP/deps/stp3/stp3_val
```

The `admlp/output_data.pkl` file is generated during model inference and is
not included in the supplementary archive.
