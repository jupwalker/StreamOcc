import torch
from local_aggregate import LocalAggregator

# ----------------------------
# 配置参数
# ----------------------------
P = 25600       # means3D 数量
Nx, Ny, Nz = 25, 25, 2  # 网格维度（可小规模调试）
reso = 3.2
s = torch.tensor([80.0, 80.0, 6.4]).cuda()  # 空间尺度
o = torch.tensor([-40.0, -40.0, -1.0]).cuda()  # 起始偏移

# ----------------------------
# 生成 pts 网格中心坐标
# ----------------------------
xxx = torch.arange(Nx, dtype=torch.float, device='cuda') * reso + 0.5 * reso + o[0]
yyy = torch.arange(Ny, dtype=torch.float, device='cuda') * reso + 0.5 * reso + o[1]
zzz = torch.arange(Nz, dtype=torch.float, device='cuda') * reso + 0.5 * reso + o[2]

# 扩展成网格
xxx = xxx[:, None, None].expand(Nx, Ny, Nz)
yyy = yyy[None, :, None].expand(Nx, Ny, Nz)
zzz = zzz[None, None, :].expand(Nx, Ny, Nz)

# 堆叠成 (Nx, Ny, Nz, 3) 并展平成 (1, N_pts, 3)
xyz = torch.stack([xxx, yyy, zzz], dim=-1)
pts = xyz.reshape(1, -1, 3)

# ----------------------------
# 初始化 LocalAggregator
# ----------------------------
a = LocalAggregator(3, Nx, Ny, Nz, [-40.0, -40.0, -1.0], reso).cuda()

# ----------------------------
# 初始化输入张量
# ----------------------------
means3D = torch.ones(1, P, 3, device='cuda') * torch.tensor([0.5, 0.5, 0.5], device='cuda')
means3D = means3D * s + o
means3D.requires_grad_(True)

opas = torch.ones(1, P, device='cuda') * 0.5
opas.requires_grad_(True)

semantics = torch.ones(1, P, 18, device='cuda') / 18.0
semantics.requires_grad_(True)

scales = torch.ones(1, P, 3, device='cuda')

cov3D = torch.eye(3, device='cuda').unsqueeze(0).unsqueeze(0).repeat(1, P, 1, 1)
cov3D.requires_grad_(True)

# ----------------------------
# 前向计算
# ----------------------------
out = a(pts, means3D, opas, semantics, scales, cov3D)
print("Output shape:", out.shape, out[625])

# ----------------------------
# 反向传播
# ----------------------------
loss = out.sum()  # 定义标量损失
loss.backward()

# ----------------------------
# 打印梯度
# ----------------------------
print("\n--- Gradients ---")
print("means3D grad sample:", means3D.grad[0, :10])
print("opas grad sample:", opas.grad[0, :10])
print("semantics grad sample:", semantics.grad[0, :5])
print("cov3D grad sample:", cov3D.grad[0, :2])
