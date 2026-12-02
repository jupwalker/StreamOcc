_base_ = ['../../_base_/default_runtime.py']

# Global
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

# Model
voxel_size = [0.4, 0.4, 0.4]
empty_idx = 17
ignore_label = 255

occ_names = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation'
]

embed_dims = 256
num_layers = 6
num_query = 1000

num_frames = 5
num_fu_frames = 6
frame_interval = 0.5

num_levels = 4
num_points = 4
num_refines = [1, 4, 16, 24, 32, 48]
multi_adj_frame_id_cfg = (0, num_frames, 1)

point_cloud_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
scale_range = [0.08, 0.64]
cov_scale_multiplier = [4.0, 4.0, 1.0]
t_range = [0, num_fu_frames * frame_interval]
scale_multiplier = 5

img_backbone = dict(
    type='ResNet',
    depth=50,
    num_stages=4,
    out_indices=(0, 1, 2, 3),
    frozen_stages=1,
    norm_cfg=dict(type='BN2d', requires_grad=True),
    norm_eval=True,
    style='pytorch',
    with_cp=False)
img_neck = dict(
    type='FPN',
    in_channels=[256, 512, 1024, 2048],
    out_channels=embed_dims,
    num_outs=num_levels)
img_norm_cfg = dict(
    mean=[123.675, 116.280, 103.530],
    std=[58.395, 57.120, 57.375],
    to_rgb=True)

model = dict(
    type='StreamOcc4DTraj',
    out_dim=256,
    use_grid_mask=False,
    data_aug=dict(
        img_color_aug=True,  # Move some augmentations to GPU
        img_norm_cfg=img_norm_cfg,
        img_pad_cfg=dict(size_divisor=32)),
    stop_prev_grad=0,
    img_backbone=img_backbone,
    img_neck=img_neck,
    pts_bbox_head=dict(
        type='OPUSHead',
        num_classes=len(occ_names),
        in_channels=embed_dims,
        num_query=num_query,
        num_fu_frames = num_fu_frames,
        pc_range=point_cloud_range,
        scale_range=scale_range,
        cov_scale_multiplier=cov_scale_multiplier,
        t_range=t_range,
        frame_interval=frame_interval,
        voxel_size=voxel_size,
        transformer=dict(
            type='OPUSTransformer',
            embed_dims=embed_dims,
            num_frames=num_frames,
            num_points=num_points,
            num_layers=num_layers,
            num_levels=num_levels,
            num_classes=len(occ_names),
            num_refines=num_refines,
            scales=[0.5],
            pc_range=point_cloud_range,
            scale_range=scale_range,
            t_range=t_range,
            num_query=num_query),
        loss_occ = dict(
            type='MultiLoss',
            loss_cfgs=[
                dict(
                    type='CELoss',
                    weight=10.0,
                    cls_weight=[
                        1.01552756, 1.06897009, 1.30013094, 1.07253735, 0.94637502, 1.10087012,
                        1.26960524, 1.06258364, 1.189019,   1.06217292, 1.00595144, 0.85706115,
                        1.03923299, 0.90867526, 0.8936431,  0.85486129, 0.8527829,  0.5       ],
                    ignore_label=ignore_label,
                    input_dict={
                        'ce_input': 'ce_input',
                        'ce_label': 'ce_label'}),
                dict(
                    type='LovaszLoss',
                    weight=1.0,
                    empty_idx=empty_idx,
                    ignore_label=0,
                    input_dict={
                        'lovasz_input': 'ce_input',
                        'lovasz_label': 'ce_label'}),
            ]
        ),
        cuda_kwargs=dict(
            scale_multiplier=scale_multiplier,
            H=200, W=200, D=16,
            pc_min=[-40.0, -40.0, -1.0],
            grid_size=0.4),
        empty_args=dict(
                mean=[0, 0, 2.2],
                scale=[1000, 1000, 1000]),
        )
)


# Data
dataset_type = 'NuScenesDatasetOccpancy4DTraj'
data_root = 'data/nuscenes/'

ida_aug_conf = {
    'resize_lim': (0.38,0.55),
    'final_dim': (256, 704),
    'bot_pct_lim': (0.0, 0.0),
    'rot_lim': (0.0, 0.0),
    'H': 900, 'W': 1600,
    'rand_flip': True
}

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles',to_float32=False,color_type='color'),
    dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=num_frames-1),
    dict(type='LoadOccGTFromFile4DTraj'),
    dict(type='RandomTransformImage',ida_aug_conf=ida_aug_conf,training=True),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(
        type='Collect4D', keys=['img', 'voxel_semantics',
                                'mask_lidar','mask_camera',
                                 'rays', 'temporal_semantics', 'temporal_rays', 'temporal_ego_states', 'temporal_trajs','temporal2ego','temporal_ego2global',
                               ],meta_keys = ('filename','ori_shape','img_shape','pad_shape','lidar2img','lidar2img_ori','img_timestamp','ego2lidar','ego2global','sample_idx',))
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles',to_float32=False,color_type='color'),
    dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=num_frames-1,test_mode=False),
    dict(type='LoadOccGTFromFile4DTraj'),  # For visualization...
    dict(type='RandomTransformImage',ida_aug_conf=ida_aug_conf,training=False),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1600, 900),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='DefaultFormatBundle3D',
                class_names=class_names,
                with_label=False),
            dict(type='Collect4D', keys=['img', 'voxel_semantics',
                                        'mask_lidar','mask_camera','temporal_semantics',
                                        'temporal_ego_states', 'temporal_trajs', 'temporal_agent_boxes', 'temporal_agent_feats',],
                 meta_keys = ['filename','box_type_3d','ori_shape','img_shape','pad_shape','sample_idx',
                              'lidar2img','lidar2img_ori','img_timestamp','ego2lidar','gt_boxes','gt_labels','occ_gt_path'])
        ])
]

input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)

share_data_config = dict(
    type=dataset_type,
    classes=class_names,
    modality=input_modality,
    stereo=False,
    filter_empty_gt=False,
    img_info_prototype='bevdet4d',
    multi_adj_frame_id_cfg=multi_adj_frame_id_cfg,
)

test_data_config = dict(
    data_root=data_root,
    pipeline=test_pipeline,
    # ann_file=data_root + 'bevdetv2-nuscenes_infos_train.pkl')
    ann_file=data_root + 'bevdetv2-nuscenes_infos_val.pkl',
    test_mode=True,
    box_type_3d='LiDAR')

data = dict(
    samples_per_gpu=2,  # with 32 GPU, Batch Size=32
    workers_per_gpu=4,
    train=dict(
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_train.pkl',
        pipeline=train_pipeline,
        classes=class_names,
        test_mode=False,
        use_valid_flag=True,
        # we use box_type_3d='LiDAR' in kitti and nuscenes dataset
        # and box_type_3d='Depth' in sunrgbd and scannet dataset.
        box_type_3d='LiDAR'),
    val=test_data_config,
    test=test_data_config)

for key in ['val', 'train', 'test']:
    data[key].update(share_data_config)

# Optimizer
optimizer = dict(type='AdamW', lr=2e-4, weight_decay=1e-2)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))
lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-3
)

checkpoint_config = dict(
    interval=48,
    # max_keep_ckpts=5,   
    save_last=True     
)

runner = dict(type='EpochBasedRunner', max_epochs=64)
evaluation = dict(interval=24)
log_config = dict(
    interval=50,
)
load_from="ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth"

revise_keys = [('backbone','img_backbone')]

# fp16 = dict(loss_scale='dynamic')
