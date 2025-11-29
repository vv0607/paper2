"""
VNN (Vector Neurons Network) Module - 完全修复版
提供SO(3)旋转等变的点云特征
位置: pcdet/models/model_utils/vnn_module.py

✅ 修复：
1. 类名改为 VNN
2. 修复 VNLinear 的维度处理错误
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VNLinear(nn.Module):
    """
    Vector Neuron Linear Layer - 修复版
    对向量的每个分量应用相同的线性变换
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 对每个向量分量应用相同的变换
        self.map_to_feat = nn.Linear(in_channels, out_channels, bias=False)
        
    def forward(self, x):
        """
        Args:
            x: (B, N, C_in, 3) vector features
        Returns:
            out: (B, N, C_out, 3)
        """
        B, N, C_in, _ = x.shape
        
        # 方法：对每个3D分量独立进行线性变换
        # (B, N, C_in, 3) -> (B, N, 3, C_in) -> (B*N*3, C_in)
        x = x.permute(0, 1, 3, 2).contiguous()  # (B, N, 3, C_in)
        x = x.view(B*N*3, C_in)  # (B*N*3, C_in)
        
        # 线性变换
        out = self.map_to_feat(x)  # (B*N*3, C_out)
        
        # 恢复形状
        out = out.view(B, N, 3, -1)  # (B, N, 3, C_out)
        out = out.permute(0, 1, 3, 2).contiguous()  # (B, N, C_out, 3)
        
        return out


class VNLeakyReLU(nn.Module):
    """Vector Neuron Leaky ReLU"""
    def __init__(self, in_channels, negative_slope=0.2):
        super().__init__()
        self.negative_slope = negative_slope
        
    def forward(self, x):
        """
        Args:
            x: (B, N, C, 3) vector features
        Returns:
            out: (B, N, C, 3)
        """
        # 计算向量长度
        norm = torch.norm(x, dim=-1, keepdim=True)  # (B, N, C, 1)
        
        # LeakyReLU on norms
        norm_relu = F.leaky_relu(norm, negative_slope=self.negative_slope)
        
        # 归一化方向（避免除零）
        eps = 1e-12
        direction = x / (norm + eps)  # (B, N, C, 3)
        
        # 重构向量
        out = direction * norm_relu
        
        return out


class VNMaxPool(nn.Module):
    """Vector Neuron Max Pooling"""
    def __init__(self, in_channels):
        super().__init__()
        
    def forward(self, x):
        """
        Args:
            x: (B, N, C, 3) vector features
        Returns:
            out: (B, C, 3) pooled vector
        """
        # 按向量长度max pooling
        norm = torch.norm(x, dim=-1)  # (B, N, C)
        max_norm, max_idx = torch.max(norm, dim=1)  # (B, C)
        
        # 获取对应的向量
        max_idx_expanded = max_idx.unsqueeze(1).unsqueeze(-1).expand(-1, 1, -1, 3)  # (B, 1, C, 3)
        out = torch.gather(x, dim=1, index=max_idx_expanded).squeeze(1)  # (B, C, 3)
        
        return out


class VNNLayer(nn.Module):
    """Single VNN Layer with residual connection"""
    def __init__(self, in_channels, out_channels, hidden_channels=None):
        super().__init__()
        
        if hidden_channels is None:
            hidden_channels = out_channels
            
        self.linear1 = VNLinear(in_channels, hidden_channels)
        self.linear2 = VNLinear(hidden_channels, out_channels)
        self.activation = VNLeakyReLU(hidden_channels)
        
        # Residual connection
        self.use_residual = (in_channels == out_channels)
        if not self.use_residual and in_channels != out_channels:
            # 如果维度不同，使用1x1卷积调整
            self.residual_transform = VNLinear(in_channels, out_channels)
        
    def forward(self, x):
        """
        Args:
            x: (B, N, C_in, 3) vector features
        Returns:
            out: (B, N, C_out, 3)
        """
        identity = x
        
        out = self.linear1(x)
        out = self.activation(out)
        out = self.linear2(out)
        
        # Residual connection
        if self.use_residual:
            out = out + identity
        elif hasattr(self, 'residual_transform'):
            out = out + self.residual_transform(identity)
            
        return out


class VNN(nn.Module):
    """
    完整的VNN模块，处理向量神经元特征
    保持旋转等变性
    """
    def __init__(self, in_channels, layer_channels=[32, 64, 128]):
        super().__init__()
        
        # VNN层
        self.layers = nn.ModuleList()
        prev_channels = in_channels
        
        for out_channels in layer_channels:
            self.layers.append(
                VNNLayer(
                    in_channels=prev_channels,
                    out_channels=out_channels
                )
            )
            prev_channels = out_channels
        
        self.out_channels = layer_channels[-1]
        
    def forward(self, vector_features):
        """
        Args:
            vector_features: (B, N, C_in, 3) 向量特征
        Returns:
            output: (B, N, C_out, 3) 输出向量特征
        """
        vector = vector_features
        
        # 逐层传播
        for layer in self.layers:
            vector = layer(vector)
        
        return vector


# 兼容性别名
VNNModule = VNN