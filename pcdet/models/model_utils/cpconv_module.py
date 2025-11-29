"""
CPFE (Camera-aware Point Feature Extraction) Module
相机感知的点特征提取模块

修复说明:
1. forward() 方法现在返回 (features, sampled_idx) 两个值
2. 如果执行了FPS采样,返回采样索引
3. 如果没有FPS采样,sampled_idx返回None
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def farthest_point_sample(xyz, npoint):
    """
    最远点采样 (FPS - Farthest Point Sampling)
    
    Args:
        xyz: (B, N, 3) 点云坐标
        npoint: int 要采样的点数
        
    Returns:
        sampled_idx: (B, npoint) 采样点的索引
    """
    device = xyz.device
    B, N, C = xyz.shape
    
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    
    return centroids


def knn_chunked(xyz, k, chunk_size=1024):
    """
    分块k-NN搜索 - 避免创建巨大的距离矩阵
    
    Args:
        xyz: (B, N, 3) 点云坐标
        k: int k个最近邻
        chunk_size: int 分块大小
        
    Returns:
        idx: (B, N, k) k-NN索引
    """
    B, N, _ = xyz.shape
    device = xyz.device
    
    idx = torch.zeros(B, N, k, dtype=torch.long, device=device)
    
    # 分块处理
    num_chunks = (N + chunk_size - 1) // chunk_size
    
    for i in range(num_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, N)
        
        # 当前chunk的点
        xyz_chunk = xyz[:, start_idx:end_idx, :]  # (B, chunk_N, 3)
        
        # 计算这个chunk到所有点的距离
        # xyz_chunk: (B, chunk_N, 3)
        # xyz: (B, N, 3)
        # 使用广播: (B, chunk_N, 1, 3) - (B, 1, N, 3) = (B, chunk_N, N, 3)
        dist = torch.sum(
            (xyz_chunk.unsqueeze(2) - xyz.unsqueeze(1)) ** 2, 
            dim=-1
        )  # (B, chunk_N, N)
        
        # 找k个最近的点
        _, idx_chunk = torch.topk(dist, k, dim=2, largest=False)  # (B, chunk_N, k)
        
        # 存储结果
        idx[:, start_idx:end_idx, :] = idx_chunk
    
    return idx


class CPConvLayer(nn.Module):
    """
    相机感知卷积层 (Camera-aware Convolution Layer)
    
    在k-NN邻域内聚合特征,同时考虑相机坐标(u,v)
    """
    def __init__(self, in_channels, out_channels, k_neighbors=16):
        super().__init__()
        self.k = k_neighbors
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # MLP: [相对坐标(3) + 特征差(in_channels) + 相对UV(2)] → out_channels
        mlp_input_dim = 3 + in_channels + 2
        
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
            nn.BatchNorm1d(out_channels)
        )
    
    def forward(self, xyz, features, uv):
        """
        Args:
            xyz: (B, N, 3) 点云坐标
            features: (B, N, C_in) 点特征
            uv: (B, N, 2) 图像坐标
            
        Returns:
            out: (B, N, C_out) 输出特征
        """
        B, N, _ = xyz.shape
        device = xyz.device
        
        # 1. k-NN搜索 - 使用分块方法避免OOM
        idx = knn_chunked(xyz, self.k)  # (B, N, k)
        
        # 2. 收集邻居的坐标、特征和UV - 使用高级索引
        batch_idx = torch.arange(B, device=device).view(B, 1, 1).expand(-1, N, self.k)
        neighbor_xyz = xyz[batch_idx, idx]  # (B, N, k, 3)
        neighbor_features = features[batch_idx, idx]  # (B, N, k, C_in)
        neighbor_uv = uv[batch_idx, idx]  # (B, N, k, 2)
        
        # 3. 计算相对量
        xyz_expanded = xyz.unsqueeze(2)  # (B, N, 1, 3)
        features_expanded = features.unsqueeze(2)  # (B, N, 1, C_in)
        uv_expanded = uv.unsqueeze(2)  # (B, N, 1, 2)
        
        relative_xyz = neighbor_xyz - xyz_expanded  # (B, N, k, 3)
        relative_features = neighbor_features - features_expanded  # (B, N, k, C_in)
        relative_uv = neighbor_uv - uv_expanded  # (B, N, k, 2)
        
        # 4. 拼接特征
        concatenated = torch.cat([
            relative_xyz,         # (B, N, k, 3)
            relative_features,    # (B, N, k, C_in)
            relative_uv          # (B, N, k, 2)
        ], dim=-1)  # (B, N, k, 3+C_in+2)
        
        # 5. 通过MLP - reshape为 (B*N*k, C) 以便BatchNorm
        concatenated_flat = concatenated.view(B * N * self.k, -1)
        concatenated_flat_t = concatenated_flat.transpose(0, 1)  # (C, B*N*k)
        out_flat = self.mlp(concatenated_flat_t.transpose(0, 1))  # (B*N*k, C_out)
        
        # 6. Reshape回来并max pooling
        out = out_flat.view(B, N, self.k, self.out_channels)  # (B, N, k, C_out)
        out = torch.max(out, dim=2)[0]  # (B, N, C_out)
        
        return out


class CPConvModule(nn.Module):
    """
    完整的CPFE模块 (Camera-aware Point Feature Extraction)
    
    通过多层CPConv提取相机感知的点特征
    支持FPS采样以减少显存占用
    """
    def __init__(self, in_channels, layer_channels=[32, 64, 128], k_neighbors=16, max_points=None):
        """
        Args:
            in_channels: int 输入特征维度 (应该是8: r,g,b,depth,xl,yl,zl,I)
            layer_channels: list 每层输出通道数
            k_neighbors: int k-NN的k值
            max_points: int or None 最大点数限制(用于FPS采样)
        """
        super().__init__()
        self.in_channels = in_channels
        self.layer_channels = layer_channels
        self.k_neighbors = k_neighbors
        self.max_points = max_points
        
        # 输入投影层
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, layer_channels[0]),
            nn.BatchNorm1d(layer_channels[0]),
            nn.ReLU()
        )
        
        # CPConv层
        self.layers = nn.ModuleList()
        for i in range(len(layer_channels)):
            in_ch = layer_channels[i-1] if i > 0 else layer_channels[0]
            out_ch = layer_channels[i]
            self.layers.append(
                CPConvLayer(in_ch, out_ch, k_neighbors)
            )
        
        # 输出维度
        self.out_channels = layer_channels[-1]
    
    def forward(self, points_13d):
        B, N, _ = points_13d.shape
        device = points_13d.device
        
        xyz = points_13d[:, :, :3]
        features = torch.cat([
            points_13d[:, :, 3:7],   # r,g,b,depth
            points_13d[:, :, 9:]     # xl,yl,zl,I
        ], dim=-1)
        uv = points_13d[:, :, 7:9]
        
        # 🔥 分层采样（近处70%，远处30%）
        sampled_idx = None
        if self.max_points is not None and N > self.max_points:
            distances = torch.norm(xyz[:, :, :2], dim=2)  # (B, N)
            near_threshold = 30.0  # 30米内为近处
            
            sampled_indices_list = []
            for b in range(B):
                dist_b = distances[b]
                near_mask = dist_b < near_threshold
                far_mask = ~near_mask
                
                near_indices = torch.where(near_mask)[0]
                far_indices = torch.where(far_mask)[0]
                
                # 70%近处 + 30%远处
                n_near = int(self.max_points * 0.7)
                n_far = self.max_points - n_near
                
                # 采样
                if len(near_indices) > n_near:
                    near_sampled = near_indices[torch.randperm(len(near_indices))[:n_near]]
                else:
                    near_sampled = near_indices
                    # 不足的从远处补
                    shortage = n_near - len(near_indices)
                    n_far += shortage
                
                if len(far_indices) > n_far:
                    far_sampled = far_indices[torch.randperm(len(far_indices))[:n_far]]
                else:
                    far_sampled = far_indices
                
                # 合并
                batch_sampled = torch.cat([near_sampled, far_sampled])
                
                # Pad到max_points
                if len(batch_sampled) < self.max_points:
                    pad_size = self.max_points - len(batch_sampled)
                    pad_indices = batch_sampled[torch.randint(0, len(batch_sampled), (pad_size,))]
                    batch_sampled = torch.cat([batch_sampled, pad_indices])
                
                sampled_indices_list.append(batch_sampled)
            
            # 应用采样
            sampled_idx = torch.stack(sampled_indices_list)
            batch_idx = torch.arange(B, device=device).view(B, 1).expand(-1, self.max_points)
            xyz = xyz[batch_idx, sampled_idx]
            features = features[batch_idx, sampled_idx]
            uv = uv[batch_idx, sampled_idx]
            
            N = self.max_points
            print(f"[CPFE] 分层采样: 近处{n_near}点 + 远处{n_far}点")
        
        # 输入投影
        features_flat = features.view(B * N, -1)
        features = self.input_proj(features_flat)
        features = features.view(B, N, -1)
        
        # 通过CPConv层
        for layer in self.layers:
            features = layer(xyz, features, uv)
        
        return features, sampled_idx



if __name__ == "__main__":
    # 测试代码
    print("="*60)
    print("测试CPFE模块")
    print("="*60)
    
    # 创建模块
    cpfe = CPConvModule(
        in_channels=8,
        layer_channels=[32, 64],
        k_neighbors=16,
        max_points=8192
    )
    
    # 创建测试数据
    B, N = 2, 10000
    points_13d = torch.randn(B, N, 13)
    
    print(f"\n输入: points_13d shape = {points_13d.shape}")
    
    # 前向传播
    features, sampled_idx = cpfe(points_13d)
    
    print(f"输出: features shape = {features.shape}")
    if sampled_idx is not None:
        print(f"      sampled_idx shape = {sampled_idx.shape}")
    else:
        print(f"      sampled_idx = None (未采样)")
    
    print("\n✅ 测试通过! CPFE模块返回 (features, sampled_idx)")