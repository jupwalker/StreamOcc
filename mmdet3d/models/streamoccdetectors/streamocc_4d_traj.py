# Copyright (c) Phigent Robotics. All rights reserved.
from .opus import OPUS
import torch
from mmdet.models import DETECTORS
from torch import nn
import numpy as np
from mmdet3d.models import builder
from mmcv.cnn import bias_init_with_prob
from mmdet3d.models.detectors.loss import l2_loss
from mmdet3d.core.bbox import Box3DMode
device = torch.device('cuda')
# occ3d-nuscenes
nusc_class_frequencies = np.array([1163161, 2309034, 188743, 2997643, 20317180, 852476, 243808, 2457947,
                                   497017, 2731022, 7224789, 214411435, 5565043, 63191967, 76098082, 128860031,
                                   141625221, 2307405309])
# from ptflops import get_model_complexity_info

def Scatter(src_dict):
    for key, value in src_dict.items():
        if isinstance(value, torch.Tensor):
            src_dict[key] = value.cuda()
        if isinstance(value, dict):
            src_dict[key] = Scatter(value)
        if isinstance(value, list):
            if isinstance(value[0], dict):
                src_dict[key] = [Scatter(v) for v in value]
            if isinstance(value[0], torch.Tensor):
                src_dict[key] = [v.cuda() for v in value]
    return src_dict


@DETECTORS.register_module()
class StreamOcc4DTraj(OPUS):
    def __init__(self,
                 out_dim=32,
                 dataset_type='Nuscenes',
                 num_classes=18,
                 test_threshold=8.5,
                 drop_out=0.1,
                 use_3d_loss=True,
                 if_render=True,
                 if_post_finetune=False,
                 num_out_query=600,
                 empty_idx=17,
                 use_focal_loss=True,
                 balance_cls_weight=True,
                 final_softplus=True,
                 use_ego_state=True,
                 **kwargs):
        super().__init__(**kwargs)
        self.dataset_type = dataset_type
        self.out_dim = out_dim
        self.num_classes = num_classes
        self.use_3d_loss = use_3d_loss
        self.test_threshold = test_threshold
        self.num_refines = self.pts_bbox_head.transformer.num_refines[-1]
        self.balance_cls_weight = balance_cls_weight
        self.final_softplus = final_softplus
        self.use_ego_state = use_ego_state
        # self.if_pretrain = if_pretrain
        self.if_render = if_render
        self.if_post_finetune = if_post_finetune
        self.empty_idx = empty_idx
        if self.balance_cls_weight:
            self.class_weights = torch.from_numpy(1 / np.log(nusc_class_frequencies[:17] + 0.001)).float()
            self.semantic_loss = nn.CrossEntropyLoss(
                weight=self.class_weights, reduction="mean"
            )
        else:
            self.semantic_loss = nn.CrossEntropyLoss(reduction="mean")

        self.use_focal_loss = use_focal_loss
        if self.use_focal_loss:
            self.focal_loss = builder.build_loss(dict(type='CustomFocalLoss'))

        self.velocity_dim = 3
        self.past_frame = 5
        self.pc_range = self.pts_bbox_head.pc_range
        
        self.plan_head = nn.Sequential(
            nn.Linear(self.velocity_dim * (self.past_frame + 2), 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.out_dim)
        )
        # self.time_embed = nn.Embedding(self.num_fu_frames, self.out_dim)
        
        self.traj_head = nn.Sequential(
            nn.Linear(self.out_dim, self.out_dim * 2),
            nn.Softplus(),
            nn.Linear(self.out_dim * 2, 2 * self.num_fu_frames),
        )
        # self.traj_mlp = nn.Sequential(
        #     nn.Linear(self.out_dim, self.out_dim * 2),
        #     nn.Softplus(),
        #     nn.Linear(self.out_dim * 2, self.out_dim),
        # )

        # self.traj_reg = nn.Linear(self.out_dim, 2)


        self.cls_branch = nn.Sequential(
            nn.Linear(self.out_dim, self.out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.out_dim, self.out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.out_dim, self.num_classes - 1)
        )

        self.l2_loss = l2_loss()

        self.box_mode_3d = Box3DMode.LIDAR
        self.planning_metric = None

        self.pred_num = torch.zeros(self.num_classes).cuda()

        self.gt_traj = list()
        self.tau = list()

        # Validation-only statistics for the two rare dynamic classes before
        # Gaussian rendering. Rows are bicycle (2) and motorcycle (6); columns
        # are query count, argmax count, probability sum, probability max,
        # per-sample top-20 probability sum, and top-20 count.
        self.register_buffer(
            '_query_class_stats',
            torch.zeros(2, 6, dtype=torch.float64),
            persistent=False)
        self._query_class_ids = (2, 6)

    @torch.no_grad()
    def reset_query_class_stats(self):
        """Reset validation statistics collected before Gaussian rendering."""
        self._query_class_stats.zero_()
        self._query_class_stats[:, 3] = float('-inf')

    @torch.no_grad()
    def _update_query_class_stats(self, query_cls):
        """Accumulate query-class probabilities before point expansion."""
        probabilities = query_cls.detach().float().softmax(dim=-1)
        predictions = probabilities.argmax(dim=-1)
        stats = self._query_class_stats
        topk = min(20, probabilities.shape[1])

        for row, class_id in enumerate(self._query_class_ids):
            class_prob = probabilities[..., class_id]
            top_values = class_prob.topk(topk, dim=1).values
            stats[row, 0] += class_prob.numel()
            stats[row, 1] += (predictions == class_id).sum()
            stats[row, 2] += class_prob.sum().double()
            stats[row, 3] = torch.maximum(
                stats[row, 3], class_prob.max().double())
            stats[row, 4] += top_values.sum().double()
            stats[row, 5] += top_values.numel()

    @torch.no_grad()
    def get_query_class_stats(self, sync_dist=False, reset=False):
        """Return query-class statistics, optionally reduced across ranks."""
        stats = self._query_class_stats.clone()
        if sync_dist and torch.distributed.is_available() \
                and torch.distributed.is_initialized():
            sum_columns = [0, 1, 2, 4, 5]
            summed = stats[:, sum_columns].contiguous()
            torch.distributed.all_reduce(
                summed, op=torch.distributed.ReduceOp.SUM)
            stats[:, sum_columns] = summed
            maxima = stats[:, 3].contiguous()
            torch.distributed.all_reduce(
                maxima, op=torch.distributed.ReduceOp.MAX)
            stats[:, 3] = maxima

        names = ('bicycle', 'motorcycle')
        result = {}
        for row, (name, class_id) in enumerate(
                zip(names, self._query_class_ids)):
            query_count = max(stats[row, 0].item(), 1.0)
            topk_count = max(stats[row, 5].item(), 1.0)
            result[name] = dict(
                class_id=class_id,
                query_count=int(stats[row, 0].item()),
                argmax_count=int(stats[row, 1].item()),
                argmax_rate=stats[row, 1].item() / query_count,
                mean_probability=stats[row, 2].item() / query_count,
                max_probability=stats[row, 3].item(),
                top20_mean=stats[row, 4].item() / topk_count)
        if reset:
            self.reset_query_class_stats()
        return result

    def init_weights(self):
        self.pts_bbox_head.init_weights()
        bias_init = bias_init_with_prob(0.01)
        nn.init.constant_(self.cls_branch[-1].bias, bias_init)

    def loss_traj(self, pred_traj, gt_traj, ego_interval):
        loss_dict = dict()
        loss_dict[f'loss_traj_{str(ego_interval)}s'] = self.l2_loss(pred_traj, gt_traj)

        return loss_dict

    def forward_test(self, img_metas, img=None, **kwargs):
        for var, name in [(img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))

        img = [img] if img is None else img

        result = self.simple_test(img_metas[0], img[0], **kwargs)

        

        return result

    def forward_backbone(self,img,img_metas,**kwargs):
        if self.use_ego_state:
            ego_states = kwargs['temporal_ego_states'][0]
            bs, _, dim_ = ego_states.shape
            ego_states = ego_states.view((bs, 1, dim_))
        else:
            # Keep the ego-query architecture and parameter count unchanged,
            # while removing all sample-specific ego-state information.
            ego_states = self.plan_head[0].weight.new_zeros(
                (img.shape[0], 1, self.plan_head[0].in_features))
        ego_feat = self.plan_head(ego_states)

        if self.training:
            img_feats = self.extract_feat(img, img_metas)
            outs = self.pts_bbox_head(img_feats, ego_feat, img_metas)
        else:
            img_feats = self.extract_feat(img, img_metas)
            outs = self.pts_bbox_head(img_feats, ego_feat, img_metas)
            # outs = self.simple_test_online(img_metas,img)

        query_pos = outs['all_refine_pts'][-1]
        query_feat = outs['query_feat']
        ego_feat_refined = outs['ego_feat']
        traj_preds = self.traj_head(ego_feat_refined)

        # B = ego_feat_refined.shape[0]
        # T = self.num_fu_frames
        # C = self.out_dim

        # ego_feat_refined = ego_feat_refined.flatten(1)
        # shared_feat = self.traj_mlp(ego_feat_refined)   # [B, C]

        # shared_feat = shared_feat.unsqueeze(1).expand(-1, T, -1)  # [B, T, C]

        # time_ids = torch.arange(T, device=shared_feat.device)
        # time_emb = self.time_embed(time_ids)            # [T, C]
        # shared_feat = shared_feat + time_emb.unsqueeze(0)  # [B, T, C]

        # traj_preds = self.traj_reg(shared_feat)         # [B, T, 2]

        query_cls = self.cls_branch(query_feat)
        if not self.training:
            self._update_query_class_stats(query_cls)
        query_cls = query_cls.unsqueeze(2)          # [2, 100, 1, 17]
        query_cls = query_cls.expand(-1, -1, self.num_refines, -1) # [2, 100, 48, 17]
        
        num_fu_frames = self.num_fu_frames
        
        query_pos = query_pos.flatten(1, 2)
        query_cls = query_cls.flatten(1, 2)
        occ_preds = self.pts_bbox_head.anchor2occ(query_cls, query_pos, num_fu_frames)
        return occ_preds, traj_preds

    def simple_test(self,
                    img_metas,
                    img=None,
                    rescale=False,
                    **kwargs):
        """Test function without augmentaiton."""

        for key in kwargs.keys():
            kwargs[key] = kwargs[key][0]

        occ_preds, traj_preds = self.forward_backbone(img, img_metas, **kwargs)
        for i in range(len(occ_preds)):
            out = occ_preds[i].argmax(dim=1, keepdim=False)
            out = out.squeeze(0)
            out = out.view(200, 200, 16)
            occ_preds[i] = out
        occ_pred = occ_preds[0]
        # self.pred_num += torch.bincount(occ_pred.flatten())
        geo_pred = torch.ones_like(occ_pred) * 17
        geo_pred[occ_pred != 17] = 0
        res_dict = {f'semantic_occ_0s': [occ_pred.cpu().numpy()],
                    f'geo_occ_0s': [geo_pred.cpu().numpy()]}

        for interval in range(self.num_fu_frames):
            occ_forecast = occ_preds[interval + 1]  # eval for single batch
            geo_forecast = torch.ones_like(occ_forecast) * 17
            geo_forecast[occ_forecast != 17] = 0
            # pred_traj_list.append(pred_traj)
            res_dict.update({
                f'semantic_occ_{int(interval + 1)}s': [occ_forecast.cpu().numpy()],
                f'geo_occ_{int(interval + 1)}s': [geo_forecast.cpu().numpy()],
            })
        res_dict['pred_traj'] = traj_preds.reshape(traj_preds.shape[0], self.num_fu_frames, 2)

        return res_dict

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      img=None,
                      voxel_semantics=None,
                      mask_camera=None,
                      **kwargs):

        temporal_semantics = kwargs['temporal_semantics']
        ce_labels = [voxel_semantics.unsqueeze(1)]
        
        losses = dict()
        spatial_shape = voxel_semantics.shape[1:]

        occ_preds, traj_preds = self.forward_backbone(img,img_metas,**kwargs)
        for i in range(len(occ_preds)-1):
            ce_labels.append(temporal_semantics[i+1]['voxel_semantics'].unsqueeze(1))
        ce_labels = torch.cat(ce_labels, dim=1).flatten(0,1)
        

        ce_inputs = torch.cat([occ_t.unflatten(-1, spatial_shape).unsqueeze(1) for occ_t in occ_preds],dim=1).flatten(0,1)
        for interval in range(self.num_fu_frames):
            traj_pred = traj_preds[..., 2 * interval: 2 * (interval + 1)]
            loss_traj = self.loss_traj(traj_pred.squeeze(1), kwargs['temporal_trajs'][:, interval, :], interval + 1)
            losses.update(loss_traj)
        
        occ_loss_dict = self.pts_bbox_head.loss_occ(
            {'ce_input': ce_inputs, 'ce_label': ce_labels})

        losses[f'ce_loss'] = occ_loss_dict['CELoss']
        losses[f'lovasz_loss'] = occ_loss_dict['LovaszLoss']
        return losses
