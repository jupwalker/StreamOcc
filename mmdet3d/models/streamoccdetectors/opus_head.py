import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmdet.models import HEADS
from mmdet.models.utils import build_transformer
from mmdet.models.builder import build_loss
from .utils import GaussianPrediction, SIGMOID_MAX, safe_sigmoid, safe_inverse_sigmoid, safe_softplus, get_rotation_matrix, cartesian
from ..localagg.local_aggregate import LocalAggregator

colors = torch.tensor([
    [1.00, 0.00, 0.00],   # 红 Red
    [1.00, 0.65, 0.00],   # 橙 Orange
    [1.00, 1.00, 0.00],   # 黄 Yellow
    [0.00, 0.50, 0.00],   # 绿 Green
    [0.00, 1.00, 1.00],   # 青 Cyan
    [0.00, 0.00, 1.00],   # 蓝 Blue
    [0.50, 0.00, 0.50],   # 紫 Purple
])

# ========== 定义复合query的维度 ==========
# 基础维度：x,y,z,t → 4维
# 尺度维度：scale_x, scale_y, scale_z → 3维
# 角度维度：yaw1(sin), yaw2(cos) → 2维
# 透明度：opacity → 1维
# 速度：vx, vy → 2维
# 时长：duration → 1维
# 总维度 = 4+3+2+1+2+1 = 13维
QUERY_DIM = 13  # 替换原来的3维

# 拆分维度索引（方便后续操作）
DIM_XYZ = slice(0, 3)    # x,y,z → 0-2
DIM_T = slice(3, 4)                # t → 3
DIM_SCALE = slice(4, 7)  # scale_x/y/z →4-6
DIM_YAW = slice(7, 9)    # yaw1/yaw2 →7-8
DIM_OPACITY = slice(9, 10)          # opacity →9
DIM_VEL = slice(10, 12)  # vx,vy →10-11
DIM_DURATION = slice(12, 13)        # duration →12

@HEADS.register_module()
class OPUSHead(BaseModule):
    def __init__(self,
                 num_classes,
                 in_channels,
                 num_query,
                 num_fu_frames,
                 transformer=None,
                 pc_range=[],
                 scale_range=[],
                 cov_scale_multiplier=(1.0, 1.0, 1.0),
                 t_range=[],
                 frame_interval=0.5,
                 empty_label=17,
                 voxel_size=[],
                 loss_occ=dict(),
                 cuda_kwargs=dict(),
                 empty_args=dict(),
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg)
        self.num_query = num_query
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.num_fu_frames = num_fu_frames
        self.fp16_enabled = False
        self.empty_label = empty_label
        self.loss_occ = build_loss(loss_occ)
        self.transformer = build_transformer(transformer)
        self.num_refines = self.transformer.num_refines
        self.embed_dims = self.transformer.embed_dims

        self.semantics_activation = 'softmax'
        self.num_fu_frames = num_fu_frames

        # prepare scene
        pc_range = torch.tensor(pc_range)
        scene_size = pc_range[3:] - pc_range[:3]
        voxel_size = torch.tensor(voxel_size)
        voxel_num = (scene_size / voxel_size).long()
        self.register_buffer('pc_range', pc_range)
        self.register_buffer('scene_size', scene_size)
        self.register_buffer('voxel_size', voxel_size)
        self.register_buffer('voxel_num', voxel_num)
        self.register_buffer(
            'scale_range', torch.tensor(scale_range, dtype=torch.float), False)
        self.register_buffer(
            'cov_scale_multiplier',
            torch.tensor(cov_scale_multiplier, dtype=torch.float), False)

        self._init_layers()

        xyz = self.get_meshgrid(pc_range, [cuda_kwargs['H'], cuda_kwargs['W'], cuda_kwargs['D']], cuda_kwargs['grid_size'])
        self.register_buffer('gt_xyz', torch.tensor(xyz)[None])
        self.register_buffer('t_range', torch.tensor(t_range, dtype=torch.float), False)
        self.frame_interval = frame_interval

        self.aggregator = LocalAggregator(**cuda_kwargs)
        self.empty_scalar = nn.Parameter(torch.ones(1, dtype=torch.float) * 10, requires_grad=True)
        self.register_buffer('empty_mean', torch.tensor(empty_args['mean'])[None, None, :])
        self.register_buffer('empty_scale', torch.tensor(empty_args['scale'])[None, None, :])
        self.register_buffer('empty_rot', torch.tensor([0., 1])[None, None, :])
        self.register_buffer('empty_sem', torch.zeros(self.num_classes + 1)[None, None, :])
        self.register_buffer('empty_opa', torch.ones(1)[None, None, :])

        # Validation-only opacity diagnostics. These buffers are intentionally
        # non-persistent so they do not affect checkpoint loading or saving.
        # Layout: sum, count, >.99, >.999, <.01, <.001, clamped, min_logit,
        # max_logit.
        self.register_buffer(
            '_opacity_stats',
            torch.tensor([0., 0., 0., 0., 0., 0., 0., float('inf'),
                          float('-inf')], dtype=torch.float64),
            persistent=False)

        # Validation-only Gaussian geometry diagnostics. Layout:
        # valid count, invalid count, scale sum/min/max (xyz), yaw-norm
        # sum/min/max, effective-scale sum (xyz), covariance lambda-max
        # sum/min/max. The buffer is non-persistent and does not affect
        # checkpoints.
        self.register_buffer(
            '_gaussian_geometry_stats',
            torch.zeros(20, dtype=torch.float64),
            persistent=False)
        self.reset_gaussian_geometry_stats()

    def _init_layers(self):
        # ========== 初始化增强版init_points ==========
        # 1. 创建Embedding层：总数=当前帧+未来帧查询点，维度=13维
        self.init_points = nn.Embedding(self.num_query, QUERY_DIM)

        # 2. 分维度初始化（按定义的取值范围）
        # 2.1 x/y/z：保持原有逻辑（x:0~1.1，y/z:0~1）
        nn.init.uniform_(self.init_points.weight[:, DIM_XYZ][:,0], 0, 1.1)  # x轴
        nn.init.uniform_(self.init_points.weight[:, DIM_XYZ][:,1:], 0, 1)   # y/z轴

        # 2.2 t（时间戳）：以 logit 形式均匀覆盖完整时间范围
        nn.init.uniform_(self.init_points.weight[:, DIM_T], 0, 1)
        with torch.no_grad():
            self.init_points.weight[:, DIM_T].copy_(
                safe_inverse_sigmoid(self.init_points.weight[:, DIM_T]))

        # 2.3 scale(xyz)：尺度归一化到0~1（小物体=0~0.3，大物体=0.7~1）
        nn.init.uniform_(self.init_points.weight[:, DIM_SCALE], 0, 1)

        # 2.4 yaw1/yaw2（sin/cos）：均匀分布在-1~1（覆盖所有角度）
        nn.init.uniform_(self.init_points.weight[:, DIM_YAW], -1, 1)

        # 2.5 opacity（不透明度）：初始化为0.5
        nn.init.constant_(self.init_points.weight[:, DIM_OPACITY], 0.5)

        # 2.6 vx,vy（速度）：初始化为0（默认所有点静止）
        nn.init.constant_(self.init_points.weight[:, DIM_VEL], 0.0)

        # 2.7 duration（时长）：均匀分布在0~1（覆盖瞬时到长期存在的物体）
        nn.init.uniform_(self.init_points.weight[:, DIM_DURATION], 0, 1)
        # self.init_points.weight.requires_grad = False

    def init_weights(self):
        self.transformer.init_weights()

    @torch.no_grad()
    def reset_opacity_stats(self):
        """Reset statistics accumulated during validation/inference."""
        self._opacity_stats.zero_()
        self._opacity_stats[7] = float('inf')
        self._opacity_stats[8] = float('-inf')

    @torch.no_grad()
    def _update_opacity_stats(self, opacity_logit):
        """Accumulate statistics from the final opacity logits of a batch."""
        logits = opacity_logit.detach().float()
        opacity = torch.sigmoid(logits)
        stats = self._opacity_stats
        stats[0] += opacity.sum().double()
        stats[1] += opacity.numel()
        stats[2] += (opacity > 0.99).sum()
        stats[3] += (opacity > 0.999).sum()
        stats[4] += (opacity < 0.01).sum()
        stats[5] += (opacity < 0.001).sum()
        stats[6] += (logits.abs() >= SIGMOID_MAX).sum()
        stats[7] = torch.minimum(stats[7], logits.min())
        stats[8] = torch.maximum(stats[8], logits.max())

    @torch.no_grad()
    def get_opacity_stats(self, reset=False):
        """Return opacity statistics accumulated on this GPU."""
        stats = self._opacity_stats.clone()
        count = max(stats[1].item(), 1.0)
        result = dict(
            count=int(stats[1].item()),
            mean=stats[0].item() / count,
            gt_099=stats[2].item() / count,
            gt_0999=stats[3].item() / count,
            lt_001=stats[4].item() / count,
            lt_0001=stats[5].item() / count,
            clamped=stats[6].item() / count,
            min_logit=stats[7].item(),
            max_logit=stats[8].item())
        if reset:
            self.reset_opacity_stats()
        return result

    @torch.no_grad()
    def reset_gaussian_geometry_stats(self):
        """Reset Gaussian scale/yaw/covariance validation statistics."""
        self._gaussian_geometry_stats.zero_()
        self._gaussian_geometry_stats[[5, 6, 7, 12, 18]] = float('inf')
        self._gaussian_geometry_stats[[8, 9, 10, 13, 19]] = float('-inf')

    @torch.no_grad()
    def _update_gaussian_geometry_stats(
            self, scales, rotations, cov_scale_multiplier=None):
        scales = scales.detach().float().reshape(-1, 3)
        rotations = rotations.detach().float().reshape(-1, 2)
        finite = torch.isfinite(scales).all(dim=-1)
        finite &= torch.isfinite(rotations).all(dim=-1)

        stats = self._gaussian_geometry_stats
        stats[1] += (~finite).sum()
        if not finite.any():
            return

        scales = scales[finite]
        rotations = rotations[finite]
        yaw_norm = torch.norm(rotations, dim=-1)

        # get_rotation_matrix() does not normalize the 2-D yaw vector. Its
        # norm therefore additionally scales the x/y covariance axes.
        effective_scales = scales.clone()
        if cov_scale_multiplier is not None:
            effective_scales *= cov_scale_multiplier.detach().float()
        effective_scales[:, :2] *= yaw_norm.unsqueeze(-1)
        covariance_lambda_max = effective_scales.square().amax(dim=-1)

        stats[0] += scales.shape[0]
        stats[2:5] += scales.sum(dim=0).double()
        stats[5:8] = torch.minimum(stats[5:8], scales.amin(dim=0).double())
        stats[8:11] = torch.maximum(stats[8:11], scales.amax(dim=0).double())
        stats[11] += yaw_norm.sum().double()
        stats[12] = torch.minimum(stats[12], yaw_norm.min().double())
        stats[13] = torch.maximum(stats[13], yaw_norm.max().double())
        stats[14:17] += effective_scales.sum(dim=0).double()
        stats[17] += covariance_lambda_max.sum().double()
        stats[18] = torch.minimum(
            stats[18], covariance_lambda_max.min().double())
        stats[19] = torch.maximum(
            stats[19], covariance_lambda_max.max().double())

    @torch.no_grad()
    def get_gaussian_geometry_stats(self, reset=False):
        """Return Gaussian geometry statistics accumulated on this GPU."""
        stats = self._gaussian_geometry_stats.clone()
        count = max(stats[0].item(), 1.0)
        result = dict(
            count=int(stats[0].item()),
            invalid=int(stats[1].item()),
            scale_mean=(stats[2:5] / count).tolist(),
            scale_min=stats[5:8].tolist(),
            scale_max=stats[8:11].tolist(),
            yaw_norm_mean=stats[11].item() / count,
            yaw_norm_min=stats[12].item(),
            yaw_norm_max=stats[13].item(),
            effective_scale_mean=(stats[14:17] / count).tolist(),
            covariance_lambda_max_mean=stats[17].item() / count,
            covariance_lambda_max_min=stats[18].item(),
            covariance_lambda_max_max=stats[19].item())
        if reset:
            self.reset_gaussian_geometry_stats()
        return result

    def forward(self, mlvl_feats, ego_feat, img_metas):

        B, Q = mlvl_feats[0].shape[0], self.num_query
        # self.init_points.weight.data.clamp_(0.0, 1.0)
        init_points = self.init_points.weight[None, :, None, :].repeat(B, 1, 1, 1)

        if getattr(self,'points_scale',None) is not None:
            # TODO
            pass
            # init_points = init_points * self.points_scale.unsqueeze(1)

            # from open3d_vis_utils import draw_scenes
            # draw_scenes(init_points.reshape(-1,3))
        query_feat = init_points.new_zeros(B, Q, self.embed_dims)
        
        query_feat, refine_pts, ego_feat = self.transformer(
            init_points,
            query_feat,
            mlvl_feats,
            ego_feat,
            img_metas=img_metas,

        )
        return dict(init_points=init_points,
                    all_refine_pts=refine_pts,
                    query_feat=query_feat,
                    ego_feat=ego_feat,
                    )

    def get_meshgrid(self, ranges, grid, reso):
        xxx = torch.arange(grid[0], dtype=torch.float) * reso + 0.5 * reso + ranges[0]
        yyy = torch.arange(grid[1], dtype=torch.float) * reso + 0.5 * reso + ranges[1]
        zzz = torch.arange(grid[2], dtype=torch.float) * reso + 0.5 * reso + ranges[2]

        xxx = xxx[:, None, None].expand(*grid)
        yyy = yyy[None, :, None].expand(*grid)
        zzz = zzz[None, None, :].expand(*grid)

        xyz = torch.stack([
            xxx, yyy, zzz
        ], dim=-1).numpy()
        return xyz # x, y, z, 3
    
    def anchor2gaussian(self, cls_scores, reg_preds):
        xyz = cartesian(reg_preds, self.pc_range)
        gs_scales = safe_sigmoid(reg_preds[..., DIM_SCALE])
        gs_scales = self.scale_range[0] + (self.scale_range[1] - self.scale_range[0]) * gs_scales
        rot = reg_preds[..., DIM_YAW]
        opacity_logit = reg_preds[..., DIM_OPACITY]
        if not self.training:
            self._update_opacity_stats(opacity_logit)
            self._update_gaussian_geometry_stats(
                gs_scales, rot, self.cov_scale_multiplier)
        opas = safe_sigmoid(opacity_logit)
        semantics = cls_scores
        
        if self.semantics_activation == 'softmax':
            semantics = semantics.softmax(dim=-1)
        elif self.semantics_activation == 'softplus':
            semantics = F.softplus(semantics)

        t = reg_preds[..., DIM_T]

        velocity = reg_preds[..., DIM_VEL]
        vel_z = torch.zeros_like(velocity[..., :1])
        velocity = torch.cat([velocity, vel_z], dim=-1)

        duration_logit = reg_preds[..., DIM_DURATION]
        duration = safe_softplus(duration_logit, min_val=0.1)
        
        t = torch.sigmoid(t) * (self.t_range[1] - self.t_range[0]) + self.t_range[0]
            
        full_frame_num = 1 + self.num_fu_frames

        t_frames = torch.arange(0, full_frame_num, dtype=torch.float32) * self.frame_interval
        t_frames = t_frames.view(1, 1, -1)
        t_offset = t_frames.to(t.device) - t
        gs_decay = torch.exp(-0.5 * (t_offset / duration) ** 2)  # (B, N, T)
        xyz_time = xyz.unsqueeze(2) + velocity.unsqueeze(2) * t_offset.unsqueeze(-1)
            
        xyz_time = self.truncate_xyz(xyz_time)
        opas_time = (opas * gs_decay).unsqueeze(-1)  # (B, N, T, 1)
        gaussians = []
        for f in range(full_frame_num):
            gaussian = GaussianPrediction(
                means=xyz_time[:, :, f, :],
                scales=gs_scales,
                rotations=rot,
                opacities=opas_time[:, :, f, :],
                semantics=semantics
            )
            gaussians.append(gaussian)
        return gaussians

    def prepare_gaussian_args(self, gaussians):
        means = gaussians.means # b, g, 3
        # Keep the original scales for CUDA neighborhood selection, while
        # using enlarged horizontal scales only in Gaussian covariance.
        radius_scales = gaussians.scales # b, g, 3
        cov_scales = radius_scales * self.cov_scale_multiplier
        rotations = gaussians.rotations # b, g, 4
        opacities = gaussians.semantics # b, g, c
        origi_opa = gaussians.opacities # b, g, 1
        
        # print('means', means.mean(dim=1))
        # print('opacitys', origi_opa.mean(dim=1))
        
        
        assert origi_opa.numel() != 0
        assert opacities.shape[-1] == self.num_classes

        opacities = torch.cat([opacities, torch.zeros_like(opacities[..., :1])], dim=-1)
        empty_mean = self.empty_mean.clone().repeat([means.shape[0], 1, 1])
        means = torch.cat([means, empty_mean], dim=1)
        empty_scale = self.empty_scale.clone().repeat(
            [radius_scales.shape[0], 1, 1])
        radius_scales = torch.cat([radius_scales, empty_scale], dim=1)
        # The synthetic empty Gaussian keeps its original covariance.
        cov_scales = torch.cat([cov_scales, empty_scale], dim=1)
        empty_rot = self.empty_rot.clone().repeat([rotations.shape[0], 1, 1])
        rotations = torch.cat([rotations, empty_rot], dim=1)
        empty_sem = self.empty_sem.clone().repeat([opacities.shape[0], 1, 1])
        empty_sem[..., self.empty_label] += self.empty_scalar
        opacities = torch.cat([opacities, empty_sem], dim=1)
        empty_opa = self.empty_opa.clone().repeat([origi_opa.shape[0], 1, 1])
        origi_opa = torch.cat([origi_opa, empty_opa], dim=1)

        bs, g, _ = means.shape
        S = torch.zeros(bs, g, 3, 3, dtype=means.dtype, device=means.device)
        S[..., 0, 0] = cov_scales[..., 0]
        S[..., 1, 1] = cov_scales[..., 1]
        S[..., 2, 2] = cov_scales[..., 2]
        R = get_rotation_matrix(rotations) # b, g, 3, 3
        M = torch.matmul(S, R)
        Cov = torch.matmul(M.transpose(-1, -2), M)
        CovInv = Cov.cpu().inverse().cuda() # b, g, 3, 3
        return means, origi_opa, opacities, radius_scales, CovInv

    def prepare_gt_xyz(self, tensor):
        B, G, C = tensor.shape
        gt_xyz = self.gt_xyz.repeat([B, 1, 1, 1, 1]).to(tensor.dtype)
        return gt_xyz

    def truncate_xyz(self, xyz):
        x_min, y_min, z_min, x_max, y_max, z_max = self.pc_range
        # 使用非原地操作，创建一个新的张量来存储截断后的坐标
        truncated_xyz = xyz.clone()  # 深拷贝，避免修改原始张量
        truncated_xyz[:, :, :, 0] = torch.clamp(xyz[:, :, :, 0], min=x_min + 1e-3, max=x_max - 1e-3)  # 截断 X 坐标
        truncated_xyz[:, :, :, 1] = torch.clamp(xyz[:, :, :, 1], min=y_min + 1e-3, max=y_max - 1e-3)  # 截断 Y 坐标
        truncated_xyz[:, :, :, 2] = torch.clamp(xyz[:, :, :, 2], min=z_min + 1e-3, max=z_max - 1e-3)  # 截断 Z 坐标
        
        return truncated_xyz
    
    def anchor2occ(self, cls_scores, reg_preds, num_fu_frames):
        gaussians = self.anchor2gaussian(cls_scores, reg_preds)
        ce_inputs = []
        for f in range(min(self.num_fu_frames + 1, num_fu_frames + 1)):
            means, origi_opa, opacities, scales, CovInv = self.prepare_gaussian_args(gaussians[f])

            gt_xyz = self.prepare_gt_xyz(reg_preds)        # bf, x, y, z, 3
            sampled_xyz = gt_xyz.flatten(1, 3).float()
            origi_opa = origi_opa.flatten(1, 2)
            
            semantics = []
            for i in range(len(sampled_xyz)):
                semantic = self.aggregator(
                    sampled_xyz[i:(i+1)], 
                    means[i:(i+1)], 
                    origi_opa[i:(i+1)],
                    opacities[i:(i+1)],
                    scales[i:(i+1)],
                    CovInv[i:(i+1)]) # n, c
                semantics.append(semantic)
            semantics = torch.stack(semantics, dim=0).transpose(1,2)
            ce_inputs.append(semantics)
        return ce_inputs
