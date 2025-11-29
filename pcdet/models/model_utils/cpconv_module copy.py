"""
CPFE (Camera-aware Point Feature Extraction) Module - 最终完整版
从SFD论文移植，用于提取相机感知的点云特征
位置: pcdet/models/model_utils/cpconv_module.py

✅ 包含所有修复：
1. 分块k-NN计算（避免OOM）
2. FPS采样（降低点数）
3. 支持max_points参数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def fps_sampling(xyz, num_samples):
    """
    Farthest Point Sampling (FPS) - 最远点采样
    
    Args:
        xyz: (B, N, 3) 点云坐标
        num_samples: 采样点数
    
    Returns:
        sampled_idx: (B, num_samples) 采样点索引
    """
    B, N, _ = xyz.shape
    device = xyz.device
    
    if N <= num_samples:
        return torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
    
    sampled_idx = torch.zeros(B, num_samples, dtype=torch.long, device=device)
    distance = torch.ones(B, N, device=device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    
    batch_indices = torch.arange(B, dtype=torch.long, device=device)
    
    for i in range(num_samples):
        sampled_idx[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=-1)[1]
    
    return sampled_idx


def chunked_knn(xyz, k, chunk_size=1000):
    """
    分块k-NN计算，避免巨大的距离矩阵导致OOM
    
    Args:
        xyz: (B, N, 3) 点云坐标
        k: k个最近邻
        chunk_size: 每次处理的点数
    
    Returns:
        idx: (B, N, k) 每个点的k个最近邻索引
    """
    B, N, _ = xyz.shape
    device = xyz.device
    
    if N <= chunk_size:
        with torch.no_grad():
            dist = torch.cdist(xyz, xyz)
            _, idx = torch.topk(dist, k=k, dim=-1, largest=False)
        return idx
    
    idx_list = []
    with torch.no_grad():
        for i in range(0, N, chunk_size):
            end_i = min(i + chunk_size, N)
            xyz_chunk = xyz[:, i:end_i, :]
            dist_chunk = torch.cdist(xyz_chunk, xyz)
            _, idx_chunk = torch.topk(dist_chunk, k=k, dim=-1, largest=False)
            idx_list.append(idx_chunk)
    
    idx = torch.cat(idx_list, dim=1)
    return idx


class CPConvLayer(nn.Module):
    """
    Camera-aware Point Convolution Layer
    在3D空间和2D图像空间同时进行特征聚合
    """
    def __init__(self, in_channels, out_channels, mid_channels=None, k_neighbors=16):
        super().__init__()
        
        if mid_channels is None:
            mid_channels = out_channels
            
        self.k = k_neighbors
        
        # 3D空间卷积
        self.conv_3d = nn.Sequential(
            nn.Conv1d(in_channels + 3, mid_channels, 1),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(),
            nn.Conv1d(mid_channels, out_channels, 1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )
        
        # 2D图像域上下文卷积
        self.conv_2d = nn.Sequential(
            nn.Conv1d(in_channels + 2, mid_channels, 1),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(),
            nn.Conv1d(mid_channels, out_channels, 1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv1d(out_channels * 2, out_channels, 1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )
        
    def forward(self, xyz, features, uv=None):
        """
        Args:
            xyz: (B, N, 3) 3D坐标
            features: (B, N, C) 点特征
            uv: (B, N, 2) 图像坐标（可选）
        Returns:
            new_features: (B, N, C_out) 输出特征
        """
        B, N, C = features.shape
        
        # 使用分块k-NN，避免OOM
        idx = chunked_knn(xyz, k=self.k, chunk_size=2000)
        
        # 使用高级索引获取邻居坐标和特征
        batch_idx = torch.arange(B, device=xyz.device).view(B, 1, 1).expand(-1, N, self.k)
        
        neighbor_xyz = xyz[batch_idx, idx]
        neighbor_features = features[batch_idx, idx]
        
        # 计算相对坐标
        xyz_expanded = xyz.unsqueeze(2)
        relative_xyz = neighbor_xyz - xyz_expanded
        
        # 拼接特征和相对坐标
        grouped_features_3d = torch.cat([neighbor_features, relative_xyz], dim=-1)
        grouped_features_3d = grouped_features_3d.permute(0, 1, 3, 2).contiguous()
        grouped_features_3d = grouped_features_3d.view(B*N, C+3, self.k)
        
        # 3D空间卷积
        feat_3d = self.conv_3d(grouped_features_3d)
        feat_3d = feat_3d.max(dim=-1)[0]
        feat_3d = feat_3d.view(B, N, -1)
        
        # 2D图像域卷积（如果有uv）
        if uv is not None:
            neighbor_uv = uv[batch_idx, idx]
            uv_expanded = uv.unsqueeze(2)
            relative_uv = neighbor_uv - uv_expanded
            
            grouped_features_2d = torch.cat([neighbor_features, relative_uv], dim=-1)
            grouped_features_2d = grouped_features_2d.permute(0, 1, 3, 2).contiguous()
            grouped_features_2d = grouped_features_2d.view(B*N, C+2, self.k)
            
            feat_2d = self.conv_2d(grouped_features_2d)
            feat_2d = feat_2d.max(dim=-1)[0]
            feat_2d = feat_2d.view(B, N, -1)
            
            fused_feat = torch.cat([feat_3d, feat_2d], dim=-1)
            fused_feat = fused_feat.permute(0, 2, 1).contiguous()
            output = self.fusion(fused_feat)
            output = output.permute(0, 2, 1).contiguous()
        else:
            output = feat_3d
        
        return output


class CPConvModule(nn.Module):
    """
    完整的CPFE模块，包含多层CPConv + FPS采样
    ✅ 包含 max_points 参数
    """
    def __init__(self, in_channels, layer_channels=[32, 64, 128], k_neighbors=16, max_points=None):
        super().__init__()
        
        self.max_points = max_points  # ✅ 接受 max_points 参数
        
        self.layers = nn.ModuleList()
        prev_channels = in_channels
        
        for out_channels in layer_channels:
            self.layers.append(
                CPConvLayer(
                    in_channels=prev_channels,
                    out_channels=out_channels,
                    k_neighbors=k_neighbors
                )
            )
            prev_channels = out_channels
        
        self.out_channels = layer_channels[-1]
        
    def forward(self, points_13d):
        """
        Args:
            points_13d: (B, N, 13) [x,y,z,r,g,b,depth,u,v,xl,yl,zl,I]
        Returns:
            features: (B, N_out, C_out) CPFE特征
            sampled_idx: (B, N_out) or None 采样点索引
        """
        B, N, _ = points_13d.shape
        
        # 如果点数过多，使用FPS采样
        sampled_idx = None
        if self.max_points is not None and N > self.max_points:
            xyz = points_13d[:, :, :3]
            sampled_idx = fps_sampling(xyz, self.max_points)
            
            batch_idx = torch.arange(B, device=points_13d.device).view(B, 1).expand(-1, self.max_points)
            points_13d = points_13d[batch_idx, sampled_idx]
            N = self.max_points
            print(f"[CPFE] FPS采样: 原{N} -> {self.max_points} 点")
        
        # 提取坐标和特征
        xyz = points_13d[:, :, :3]
        rgb = points_13d[:, :, 3:6]
        uv = points_13d[:, :, 7:9]
        xyz_lidar = points_13d[:, :, 9:12]
        intensity = points_13d[:, :, 12:13]
        
        # 拼接所有特征作为输入
        features = torch.cat([
            rgb,
            intensity,
            xyz_lidar,
            points_13d[:, :, 6:7]
        ], dim=-1)
        
        # 逐层传播
        for layer in self.layers:
            features = layer(xyz, features, uv)
        
        return features, sampled_idx