import torch
import torch.nn as nn

from .vfe_template import VFETemplate


class MeanVFE(VFETemplate):
    def __init__(self, model_cfg, num_point_features, **kwargs):
        super().__init__(model_cfg)
        # ✅ 修复：使用传入的维度
        self.num_point_features = num_point_features
        print(f"[DEBUG] MeanVFE initialized with num_point_features: {num_point_features}")

    def get_output_feature_dim(self):
        return self.num_point_features

    def forward(self, batch_dict, **kwargs):
        """
        支持双路径:
        1. 如果有voxels_pseudo: 处理双路径,但最终只输出原始点云的4维特征
        2. 如果没有: 单路径处理
        """
        # ✅ 检查是否有双路径数据
        if 'voxels' in batch_dict and 'voxels_pseudo' in batch_dict:
            # 双路径:但只使用原始点云
            voxels = batch_dict['voxels']
            voxel_num_points = batch_dict['voxel_num_points']
            
            # 转换为Tensor
            if not isinstance(voxels, torch.Tensor):
                voxels = torch.from_numpy(voxels).float()
            if not isinstance(voxel_num_points, torch.Tensor):
                voxel_num_points = torch.from_numpy(voxel_num_points).float()
            
            # 平均池化
            voxel_count = voxel_num_points.view(-1, 1).type_as(voxels)
            voxel_features = voxels.sum(dim=1) / voxel_count.clamp(min=1.0)
            
            print(f"[DEBUG MeanVFE] Dual-path mode: using only original voxels")
            print(f"[DEBUG MeanVFE] Original voxels shape: {voxels.shape}")
            print(f"[DEBUG MeanVFE] Output features shape: {voxel_features.shape}")
            
            # 伪点云数据保留在batch_dict中,供CPFE+VNN使用
            # 但VFE只输出原始点云的特征
            
        else:
            # 单路径
            voxel_features, voxel_num_points = batch_dict['voxels'], batch_dict['voxel_num_points']
            
            if not isinstance(voxel_features, torch.Tensor):
                voxel_features = torch.from_numpy(voxel_features).float()
            if not isinstance(voxel_num_points, torch.Tensor):
                voxel_num_points = torch.from_numpy(voxel_num_points).float()
            
            voxel_count = voxel_num_points.view(-1, 1).type_as(voxel_features)
            points_mean = voxel_features.sum(dim=1, keepdim=False)
            voxel_features = points_mean / voxel_count.clamp(min=1.0)
            
            print(f"[DEBUG MeanVFE] Single-path mode")
            print(f"[DEBUG MeanVFE] Output features shape: {voxel_features.shape}")
        
        batch_dict['voxel_features'] = voxel_features
        return batch_dict