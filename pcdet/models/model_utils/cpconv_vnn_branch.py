"""
CPFE+VNN分支 - 最终完整版
位置: pcdet/models/model_utils/cpconv_vnn_branch.py

✅ 包含所有修复：
1. 支持单参数调用（兼容原代码）
2. 标量→向量转换层（修复维度错误）
3. 支持max_points参数
4. 返回sampled_idx
"""

import torch
import torch.nn as nn


class CPConvVNNBranch(nn.Module):
    """
    CPFE+VNN联合分支
    类名必须是 CPConvVNNBranch（不是CPFEVNNBranch）
    """
    def __init__(self, cpfe_config_or_combined, vnn_config=None):
        super().__init__()
        
        # ✅ 兼容两种调用方式
        if vnn_config is None:
            # 方式1: 传入单个嵌套配置
            combined_config = cpfe_config_or_combined
            if isinstance(combined_config, dict):
                cpfe_config = combined_config.get('CPFE_CONFIG', combined_config)
                vnn_config = combined_config.get('VNN_CONFIG', {})
            else:
                # EasyDict对象
                cpfe_config = getattr(combined_config, 'CPFE_CONFIG', combined_config)
                vnn_config = getattr(combined_config, 'VNN_CONFIG', {})
        else:
            # 方式2: 传入两个独立配置
            cpfe_config = cpfe_config_or_combined
        
        # 转为dict
        if not isinstance(cpfe_config, dict):
            cpfe_config = dict(cpfe_config)
        if not isinstance(vnn_config, dict):
            vnn_config = dict(vnn_config)
        
        # 1. CPFE模块
        from .cpconv_module import CPConvModule
        
        # ✅ 确保传入 max_points 参数
        self.cpfe = CPConvModule(
            in_channels=cpfe_config['IN_CHANNELS'],
            layer_channels=cpfe_config['LAYER_CHANNELS'],
            k_neighbors=cpfe_config['K_NEIGHBORS'],
            # k=cpfe_config['K_NEIGHBORS'],
            max_points=cpfe_config.get('MAX_POINTS', None)  # ✅ 关键参数
        )
        
        cpfe_out_channels = cpfe_config['LAYER_CHANNELS'][-1]
        
        # 2. ✅ 标量→向量转换层
        vnn_in_channels = vnn_config['VECTOR_CHANNELS'][0]
        
        self.scalar_to_vector = nn.Sequential(
            nn.Linear(cpfe_out_channels, vnn_in_channels * 3),
            nn.BatchNorm1d(vnn_in_channels * 3),
            nn.ReLU()
        )
        
        # 3. VNN模块
        from .vnn_module import VNN
        
        self.vnn = VNN(
            in_channels=vnn_in_channels,
            layer_channels=vnn_config['VECTOR_CHANNELS']
        )
        
        self.out_channels = vnn_config['VECTOR_CHANNELS'][-1]
        
    def forward(self, points_13d):
        """
        Args:
            points_13d: (B, N, 13) 13D点云数据
        
        Returns:
            features: (B, N, C_out) 融合后的特征
            sampled_idx: (B, N') or None 采样索引
        """
        # 1. CPFE提取标量特征
        cpfe_feat, sampled_idx = self.cpfe(points_13d)  # ✅ 接收两个返回值
        
        B, N, C_cpfe = cpfe_feat.shape
        
        # 2. 标量→向量转换
        cpfe_feat_flat = cpfe_feat.view(B * N, C_cpfe)
        vector_feat = self.scalar_to_vector(cpfe_feat_flat)
        
        C_vector = vector_feat.shape[-1] // 3
        vector_feat = vector_feat.view(B, N, C_vector, 3)
        
        # 3. VNN处理向量特征
        vnn_feat = self.vnn(vector_feat)
        
        # 4. 向量→标量（取范数）
        output = torch.norm(vnn_feat, dim=-1)
        
        return output, sampled_idx  # ✅ 返回两个值


# 兼容性别名
CPFEVNNBranch = CPConvVNNBranch