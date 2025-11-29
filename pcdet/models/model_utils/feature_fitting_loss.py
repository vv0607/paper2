"""
Feature Fitting Loss Module
用于对齐伪点云特征和LiDAR特征
位置: pcdet/models/model_utils/feature_fitting_loss.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureFittingLoss(nn.Module):
    """
    特征拟合损失，包含三种损失：
    1. 回归损失：让伪点云特征接近LiDAR特征
    2. 对比损失：InfoNCE，增强特征判别性
    3. 分布对齐：MMD，对齐特征分布
    """
    def __init__(self, config):
        super().__init__()
        
        loss_config = config.get('LOSS_CONFIG', {})
        
        # 损失权重
        self.use_regression = loss_config.get('USE_REGRESSION', True)
        self.use_contrastive = loss_config.get('USE_CONTRASTIVE', True)
        self.use_distribution = loss_config.get('USE_DISTRIBUTION', True)
        
        self.regression_weight = loss_config.get('REGRESSION_WEIGHT', 1.0)
        self.contrastive_weight = loss_config.get('CONTRASTIVE_WEIGHT', 0.5)
        self.distribution_weight = loss_config.get('DISTRIBUTION_WEIGHT', 0.1)
        
        # InfoNCE温度参数
        self.temperature = loss_config.get('TEMPERATURE', 0.07)
        
    def regression_loss(self, pseudo_feat, lidar_feat, lidar_valid):
        """
        回归损失：Smooth L1
        Args:
            pseudo_feat: (B, N, C) 伪点云特征
            lidar_feat: (B, N, C) LiDAR特征
            lidar_valid: (B, N) bool掩码
        Returns:
            loss: scalar
        """
        # 只计算有效配对点的损失
        loss = F.smooth_l1_loss(
            pseudo_feat[lidar_valid],
            lidar_feat[lidar_valid],
            reduction='mean'
        )
        return loss
    
    def contrastive_loss(self, pseudo_feat, lidar_feat, lidar_valid):
        """
        对比损失：InfoNCE
        正样本：配对成功的伪点云和LiDAR点
        负样本：其他点
        
        Args:
            pseudo_feat: (B, N, C) 伪点云特征
            lidar_feat: (B, N, C) LiDAR特征
            lidar_valid: (B, N) bool掩码
        Returns:
            loss: scalar
        """
        B, N, C = pseudo_feat.shape
        
        # 提取有效配对的点
        pseudo_valid = pseudo_feat[lidar_valid]  # (M, C)
        lidar_valid_feat = lidar_feat[lidar_valid]  # (M, C)
        
        if len(pseudo_valid) == 0:
            return torch.tensor(0.0, device=pseudo_feat.device)
        
        # 归一化特征
        pseudo_norm = F.normalize(pseudo_valid, dim=-1)  # (M, C)
        lidar_norm = F.normalize(lidar_valid_feat, dim=-1)  # (M, C)
        
        # 计算相似度矩阵
        similarity = torch.mm(pseudo_norm, lidar_norm.t()) / self.temperature  # (M, M)
        
        # 对角线是正样本
        labels = torch.arange(len(pseudo_norm), device=pseudo_feat.device)
        
        # InfoNCE损失
        loss = F.cross_entropy(similarity, labels)
        
        return loss
    
    def distribution_loss(self, pseudo_feat, lidar_feat, lidar_valid):
        """
        分布对齐损失：MMD (Maximum Mean Discrepancy)
        使用RBF核
        
        Args:
            pseudo_feat: (B, N, C) 伪点云特征
            lidar_feat: (B, N, C) LiDAR特征
            lidar_valid: (B, N) bool掩码
        Returns:
            loss: scalar
        """
        # 提取有效配对的点
        pseudo_valid = pseudo_feat[lidar_valid]  # (M, C)
        lidar_valid_feat = lidar_feat[lidar_valid]  # (M, C)
        
        if len(pseudo_valid) == 0:
            return torch.tensor(0.0, device=pseudo_feat.device)
        
        # 随机采样（避免计算量过大）
        max_samples = 1000
        if len(pseudo_valid) > max_samples:
            indices = torch.randperm(len(pseudo_valid))[:max_samples]
            pseudo_valid = pseudo_valid[indices]
            lidar_valid_feat = lidar_valid_feat[indices]
        
        # 计算MMD
        def rbf_kernel(x, y, sigma=1.0):
            """RBF核函数"""
            x_size = x.size(0)
            y_size = y.size(0)
            dim = x.size(1)
            
            x = x.unsqueeze(1)  # (x_size, 1, dim)
            y = y.unsqueeze(0)  # (1, y_size, dim)
            
            distances = ((x - y) ** 2).sum(2)  # (x_size, y_size)
            return torch.exp(-distances / (2 * sigma ** 2))
        
        # 计算三项
        xx = rbf_kernel(pseudo_valid, pseudo_valid).mean()
        yy = rbf_kernel(lidar_valid_feat, lidar_valid_feat).mean()
        xy = rbf_kernel(pseudo_valid, lidar_valid_feat).mean()
        
        mmd_loss = xx + yy - 2 * xy
        
        return mmd_loss
    
    def forward(self, pseudo_feat, lidar_feat, lidar_valid):
        """
        计算总特征拟合损失
        
        Args:
            pseudo_feat: (B, N, C) 伪点云特征
            lidar_feat: (B, N, C) LiDAR特征
            lidar_valid: (B, N) bool掩码
        Returns:
            loss: scalar
            loss_dict: 各项损失的字典
        """
        loss_dict = {}
        total_loss = 0.0
        
        # 回归损失
        if self.use_regression:
            reg_loss = self.regression_loss(pseudo_feat, lidar_feat, lidar_valid)
            loss_dict['feat_fit_regression'] = reg_loss.item()
            total_loss += self.regression_weight * reg_loss
        
        # 对比损失
        if self.use_contrastive:
            con_loss = self.contrastive_loss(pseudo_feat, lidar_feat, lidar_valid)
            loss_dict['feat_fit_contrastive'] = con_loss.item()
            total_loss += self.contrastive_weight * con_loss
        
        # 分布对齐损失
        if self.use_distribution:
            dist_loss = self.distribution_loss(pseudo_feat, lidar_feat, lidar_valid)
            loss_dict['feat_fit_distribution'] = dist_loss.item()
            total_loss += self.distribution_weight * dist_loss
        
        loss_dict['loss_feature_fitting'] = total_loss.item()
        
        return total_loss, loss_dict