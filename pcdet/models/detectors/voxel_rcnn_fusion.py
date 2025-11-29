"""
VoxelRCNN Fusion检测器 - 支持图像融合、CBAM注意力和13D+CPFE+VNN
位置: pcdet/models/detectors/voxel_rcnn_fusion.py

集成功能：
1. FocalConv 3D骨干网络 (VoxelBackBone8xFocal)
2. 图像分支 + CBAM注意力机制
3. LI-Fusion多模态融合模块
4. 13D点云 + CPFE + VNN分支（新增）
5. 特征拟合损失（新增）
"""

import torch
import torch.nn as nn
from .detector3d_template import Detector3DTemplate
from ..fusion_modules.epnet_ported_fusion import LI_FusionModule_ClassAware


class VoxelRCNNFusion(Detector3DTemplate):
    """
    VoxelRCNN融合检测器（完整版）
    """
    
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        
        # ========== 原有配置标志 ==========
        self.use_image_branch = model_cfg.get('USE_IMAGE_BRANCH', False)
        self.use_fusion = model_cfg.get('USE_FUSION', False)
        
        # ========== 新增配置标志 ==========
        self.use_13d_points = model_cfg.get('USE_13D_POINTS', False)
        self.use_cpfe_vnn = model_cfg.get('USE_CPFE_VNN', False)
        self.use_feature_fitting = model_cfg.get('USE_FEATURE_FITTING', False)
        
        # 构建网络模块
        self.module_list = self.build_networks()
        
        # ========== 原有模块：图像分支 ==========
        if self.use_image_branch:
            self.build_image_branch()
            
        # ========== 原有模块：融合模块 ==========
        if self.use_fusion and self.use_image_branch:
            self.build_fusion_modules()
        
        # ========== 新增模块：CPFE+VNN分支 ==========
        if self.use_13d_points and self.use_cpfe_vnn:
            self._build_cpfe_vnn_branch()
        
        # ========== 新增模块：特征拟合 ==========
        if self.use_feature_fitting and self.use_cpfe_vnn:
            self._build_feature_fitting_module()

    # ============================================================
    # 原有方法：图像分支和融合模块
    # ============================================================
    
    def build_image_branch(self):
        """构建图像特征提取分支(带CBAM)"""
        from ..backbones_2d.cbam_attention import ImageBackboneWithCBAM
        
        # 图像主干网络配置
        image_cfg = self.model_cfg.get('IMAGE_BACKBONE', {
            'IN_CHANNELS': 3,
            'BASE_CHANNELS': 64,
            'NUM_STAGES': 4,
            'OUT_CHANNELS': 256,
            'USE_CBAM': True,
            'CBAM_REDUCTION': 16
        })
        
        self.image_backbone = ImageBackboneWithCBAM(image_cfg)
        print(f"[INFO] 图像分支已启用，使用CBAM注意力机制")
        
    def build_fusion_modules(self):
        """构建融合模块"""
        # 融合模块配置
        fusion_cfg = self.model_cfg.get('FUSION_CONFIG', {
            'IN_CHANNELS_3D': 64,
            'IN_CHANNELS_2D': 256,
            'OUT_CHANNELS': 64,
            'MID_CHANNELS': 128,
            'FUSION_STAGES': ['x_conv3']  # 在哪些阶段进行融合
        })
        
        self.fusion_stages = fusion_cfg.get('FUSION_STAGES', ['x_conv3'])
        
        # 为每个融合阶段创建融合模块
        self.fusion_modules = nn.ModuleDict()
        for stage in self.fusion_stages:
            self.fusion_modules[stage] = LI_FusionModule_ClassAware(fusion_cfg)
            
        print(f"[INFO] 融合模块已启用，融合阶段: {self.fusion_stages}")

    # ============================================================
    # 新增方法：CPFE+VNN和特征拟合
    # ============================================================  
    def _build_cpfe_vnn_branch(self):
        """构建CPFE+VNN分支"""
        if not self.model_cfg.get('USE_CPFE_VNN', False):
            return
        
        from ..model_utils.cpconv_vnn_branch import CPConvVNNBranch
        
        cpfe_vnn_cfg = self.model_cfg.CPFE_VNN_CONFIG
        
        if not isinstance(cpfe_vnn_cfg, dict):
            cpfe_vnn_cfg = dict(cpfe_vnn_cfg)
        
        if 'CPFE_CONFIG' not in cpfe_vnn_cfg:
            cpfe_vnn_cfg['CPFE_CONFIG'] = {}
        
        cpfe_vnn_cfg['CPFE_CONFIG']['MAX_POINTS'] = 8192
        
        self.cpfe_vnn_branch = CPConvVNNBranch(cpfe_vnn_cfg)
        
        print(f"[VoxelRCNNFusion] CPFE+VNN分支构建完成")
    
    def _build_feature_fitting_module(self):
        """构建特征拟合模块"""
        from ..model_utils.feature_fitting_loss import FeatureFittingLoss
        
        fitting_cfg = self.model_cfg.get('FEATURE_FITTING_CONFIG', {
            'LOSS_CONFIG': {
                'USE_REGRESSION': True,
                'REGRESSION_WEIGHT': 1.0,
                'USE_CONTRASTIVE': True,
                'CONTRASTIVE_WEIGHT': 0.5,
                'USE_DISTRIBUTION': True,
                'DISTRIBUTION_WEIGHT': 0.1,
                'TEMPERATURE': 0.07
            }
        })
        
        self.feature_fitting_loss = FeatureFittingLoss(fitting_cfg)
        self.fitting_loss_weight = self.model_cfg.get('FITTING_LOSS_WEIGHT', 0.5)
        print(f"[INFO] 特征拟合模块已启用，总权重: {self.fitting_loss_weight}")

    # ============================================================
    # 主要前向传播
    # ============================================================

    def forward(self, batch_dict):
        """
        前向传播
        Args:
            batch_dict: 批次数据字典
                - voxels: 体素特征
                - voxel_coords: 体素坐标
                - images: RGB图像 (B, 3, H, W) [如果使用图像分支]
                - points: (B*N, 14) [batch_id, x,y,z,r,g,b,depth,u,v,xl,yl,zl,I]  [如果使用13D]
                - lidar_valid: (B*N, 2) [batch_id, valid]  [如果使用13D]
                - calib: 相机标定信息
        Returns:
            训练时: (loss_dict, tb_dict, disp_dict)
            测试时: (pred_dicts, recall_dicts)
        """
        if 'gt_boxes' in batch_dict:
            gt_boxes = batch_dict['gt_boxes']  # (B, M, 7) or (B, M, 8)
            
            if gt_boxes.shape[-1] == 7:
                # 缺少 class_id，添加默认值
                B, M = gt_boxes.shape[0], gt_boxes.shape[1]
                
                # 为单类别检测添加 class_id=1
                default_class_id = torch.ones((B, M, 1), 
                                            dtype=gt_boxes.dtype,
                                            device=gt_boxes.device)
                
                # 拼接：(B, M, 7) + (B, M, 1) = (B, M, 8)
                batch_dict['gt_boxes'] = torch.cat([gt_boxes, default_class_id], dim=-1)
                
                print(f"[INFO VoxelRCNN] GT boxes维度补齐: {gt_boxes.shape} -> {batch_dict['gt_boxes'].shape}")
        # ========== 1. 图像特征提取（原有） ==========
        if self.use_image_branch:
            batch_dict = self.image_backbone(batch_dict)
        
        # ========== 2. CPFE+VNN特征提取（新增） ==========
        if self.use_13d_points and self.use_cpfe_vnn:
            self._extract_cpfe_vnn_features(batch_dict)
        
        # ========== 3. 3D体素特征提取和融合（原有） ==========
        for i, cur_module in enumerate(self.module_list):
            batch_dict = cur_module(batch_dict)
            
            # 在指定阶段进行图像-点云融合（原有）
            if self.use_fusion and self.use_image_branch:
                if hasattr(cur_module, '__class__'):
                    module_name = cur_module.__class__.__name__
                    
                    # 在3D backbone之后进行融合
                    if 'VoxelBackBone8xFocal' in module_name or 'BACKBONE_3D' in str(self.module_list[i]):
                        self._apply_fusion(batch_dict)

        # ========== 4. 计算损失或后处理 ==========
        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            
            # 新增：特征拟合损失
            if self.use_feature_fitting and self.use_cpfe_vnn:
                fitting_loss, fitting_loss_dict = self._compute_feature_fitting_loss(batch_dict)
                loss += self.fitting_loss_weight * fitting_loss
                tb_dict.update(fitting_loss_dict)
            
            ret_dict = {
                'loss': loss,
                'loss_rpn': tb_dict.get('loss_rpn', loss),
                'loss_rcnn': tb_dict.get('loss_rcnn', loss * 0)
            }
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts

    # ============================================================
    # 辅助方法
    # ============================================================
    
    def _extract_cpfe_vnn_features(self, batch_dict):
        """
        提取CPFE+VNN特征（新增）
        从13D点云中提取特征
        """
        if 'points' not in batch_dict:
            return
        
        points = batch_dict['points']  # (B*N, 14) [batch_id, x,y,z,r,g,b,depth,u,v,xl,yl,zl,I]
        
        # 分离batch_id和13D特征
        batch_size = batch_dict['batch_size']
        batch_ids = points[:, 0].long()
        points_13d = points[:, 1:]  # (B*N, 13)
        
        # 按batch组织点云
        points_13d_list = []
        max_points = 0
        for b in range(batch_size):
            mask = (batch_ids == b)
            pts = points_13d[mask]  # (N_b, 13)
            points_13d_list.append(pts)
            max_points = max(max_points, len(pts))
        
        # Padding到相同长度
        points_13d_padded = torch.zeros(
            (batch_size, max_points, 13),
            dtype=points_13d.dtype,
            device=points_13d.device
        )
        for b, pts in enumerate(points_13d_list):
            points_13d_padded[b, :len(pts)] = pts
        
        # 通过CPFE+VNN提取特征
        # cpfe_vnn_features = self.cpfe_vnn_branch(points_13d_padded)  # (B, N, C)
        cpfe_vnn_features, sampled_idx = self.cpfe_vnn_branch(points_13d_padded)
        if sampled_idx is not None:
            batch_dict['cpfe_sampled_idx'] = sampled_idx
            print(f"[INFO] FPS采样索引已保存: {sampled_idx.shape}")
        
        # 保存到batch_dict
        batch_dict['cpfe_vnn_features'] = cpfe_vnn_features
        batch_dict['points_13d_padded'] = points_13d_padded
    
    # 完整修复后的 _compute_feature_fitting_loss 方法
    # 解决 lidar_feat 维度不匹配问题

    def _compute_feature_fitting_loss(self, batch_dict):
        """
        计算特征拟合损失（新增）
        """
        if 'cpfe_vnn_features' not in batch_dict or 'lidar_valid' not in batch_dict:
            return torch.tensor(0.0, device=batch_dict['points'].device), {}
        
        # CPFE+VNN特征（作为伪点云特征）
        pseudo_feat = batch_dict['cpfe_vnn_features']  # (B, N_sampled, C)
        
        # ===== 🔥🔥🔥 关键修复1：采样 points_13d 🔥🔥🔥 =====
        if 'cpfe_sampled_idx' in batch_dict:
            # 有FPS采样，需要采样points_13d
            sampled_idx = batch_dict['cpfe_sampled_idx']  # (B, N_sampled)
            points_13d_original = batch_dict['points_13d_padded']  # (B, N_original, 13)
            
            print(f"[DEBUG] 原始 points_13d: {points_13d_original.shape}")
            print(f"[DEBUG] sampled_idx: {sampled_idx.shape}")
            
            B = points_13d_original.shape[0]
            N_sampled = sampled_idx.shape[1]
            
            # 采样points_13d
            points_13d = torch.zeros((B, N_sampled, 13), 
                                    dtype=points_13d_original.dtype,
                                    device=points_13d_original.device)
            
            for b in range(B):
                cur_sampled_idx = sampled_idx[b]  # (N_sampled,)
                # 确保索引不越界
                valid_idx_mask = cur_sampled_idx < points_13d_original.shape[1]
                valid_idx = cur_sampled_idx[valid_idx_mask]
                
                if len(valid_idx) > 0:
                    points_13d[b, :len(valid_idx)] = points_13d_original[b, valid_idx]
            
            print(f"[INFO] points_13d已采样: {points_13d_original.shape} -> {points_13d.shape}")
        else:
            # 没有FPS采样，使用原始数据
            points_13d = batch_dict['points_13d_padded']
            print(f"[WARNING] 没有找到 cpfe_sampled_idx，使用原始 points_13d: {points_13d.shape}")
        # ===== 🔥🔥🔥 修复1结束 🔥🔥🔥 =====
        
        # LiDAR特征（从13D点云的后3维提取简单特征）
        # 现在 points_13d 是采样后的 (B, N_sampled, 13)
        lidar_xyz = points_13d[:, :, 9:12]  # (B, N_sampled, 3)
        lidar_intensity = points_13d[:, :, 12:13]  # (B, N_sampled, 1)
        
        # 简单MLP提取LiDAR特征
        if not hasattr(self, 'lidar_feat_mlp'):
            self.lidar_feat_mlp = nn.Sequential(
                nn.Linear(4, 64),
                nn.ReLU(),
                nn.Linear(64, pseudo_feat.size(2))
            ).to(pseudo_feat.device)
        
        lidar_feat_input = torch.cat([lidar_xyz, lidar_intensity], dim=-1)  # (B, N_sampled, 4)
        B, N, _ = lidar_feat_input.shape
        lidar_feat_input_flat = lidar_feat_input.reshape(B*N, -1)
        lidar_feat = self.lidar_feat_mlp(lidar_feat_input_flat).reshape(B, N, -1)
        # 现在 lidar_feat 是 (B, N_sampled, C)，维度正确 ✅
        
        # ===== 🔥🔥🔥 关键修复2：采样 lidar_valid 🔥🔥🔥 =====
        lidar_valid_data = batch_dict['lidar_valid']  # (B*N_original, 2) [batch_id, valid]
        batch_ids = lidar_valid_data[:, 0].long()
        valid_flags = lidar_valid_data[:, 1].bool()
        
        if 'cpfe_sampled_idx' in batch_dict:
            sampled_idx = batch_dict['cpfe_sampled_idx']  # (B, N_sampled)
            
            # 先重组原始的lidar_valid
            N_original = max([torch.sum(batch_ids == b).item() for b in range(batch_dict['batch_size'])])
            lidar_valid_original = torch.zeros((batch_dict['batch_size'], N_original), 
                                            dtype=torch.bool, 
                                            device=pseudo_feat.device)
            
            for b in range(batch_dict['batch_size']):
                mask = (batch_ids == b)
                valid_b = valid_flags[mask]
                lidar_valid_original[b, :len(valid_b)] = valid_b
            
            print(f"[DEBUG] 原始 lidar_valid: {lidar_valid_original.shape}")
            
            # 使用采样索引采样lidar_valid
            N_sampled = sampled_idx.shape[1]
            lidar_valid_mask = torch.zeros((batch_dict['batch_size'], N_sampled), 
                                        dtype=torch.bool, 
                                        device=pseudo_feat.device)
            
            for b in range(batch_dict['batch_size']):
                cur_sampled_idx = sampled_idx[b]  # (N_sampled,)
                # 确保索引不越界
                valid_idx_mask = cur_sampled_idx < lidar_valid_original.shape[1]
                valid_idx = cur_sampled_idx[valid_idx_mask]
                
                if len(valid_idx) > 0:
                    lidar_valid_mask[b, :len(valid_idx)] = lidar_valid_original[b, valid_idx]
            
            print(f"[INFO] lidar_valid已采样: {lidar_valid_mask.shape}")
        else:
            # 没有FPS采样，使用原始逻辑
            lidar_valid_mask = torch.zeros((batch_dict['batch_size'], N), 
                                        dtype=torch.bool, 
                                        device=pseudo_feat.device)
            
            for b in range(batch_dict['batch_size']):
                mask = (batch_ids == b)
                valid_b = valid_flags[mask]
                lidar_valid_mask[b, :len(valid_b)] = valid_b
        # ===== 🔥🔥🔥 修复2结束 🔥🔥🔥 =====
        
        # 最终检查维度是否匹配
        print(f"[DEBUG] 最终维度检查:")
        print(f"  pseudo_feat: {pseudo_feat.shape}")
        print(f"  lidar_feat: {lidar_feat.shape}")
        print(f"  lidar_valid_mask: {lidar_valid_mask.shape}")
        
        # 计算特征拟合损失
        fitting_loss, loss_dict = self.feature_fitting_loss(
            pseudo_feat, lidar_feat, lidar_valid_mask
        )
        
        return fitting_loss, loss_dict

    def _apply_fusion(self, batch_dict):
        """
        应用多模态融合（原有方法）
        在指定的3D特征层与图像特征进行融合
        """
        if batch_dict.get('image_features') is None:
            return
        
        image_features = batch_dict['image_features']
        
        # 对指定阶段的特征进行融合
        for stage in self.fusion_stages:
            if stage in batch_dict:
                # 获取3D稀疏特征
                sparse_features = batch_dict[stage]
                
                if hasattr(sparse_features, 'features') and hasattr(sparse_features, 'indices'):
                    # SpConv格式
                    voxel_features = sparse_features.features
                    voxel_coords = sparse_features.indices
                    
                    # 应用融合
                    fused_features = self.fusion_modules[stage](
                        voxel_features=voxel_features,
                        voxel_coords=voxel_coords,
                        image_features=image_features,
                        batch_dict=batch_dict
                    )
                    
                    # 更新特征
                    sparse_features.features = fused_features
                    batch_dict[stage] = sparse_features
                    
                    # print(f"[DEBUG] 已在 {stage} 阶段应用融合")

    def get_training_loss(self):
        """计算训练损失（原有方法）"""
        disp_dict = {}
        loss = 0
        
        # RPN损失
        loss_rpn, tb_dict = self.dense_head.get_loss()
        tb_dict['loss_rpn'] = loss_rpn
        loss = loss + loss_rpn

        # Point Head损失(如果有)
        if self.point_head is not None:
            loss_point, tb_dict = self.point_head.get_loss(tb_dict)
            loss = loss + loss_point

        # RCNN损失
        loss_rcnn, tb_dict = self.roi_head.get_loss(tb_dict)
        tb_dict['loss_rcnn'] = loss_rcnn
        loss = loss + loss_rcnn

        return loss, tb_dict, disp_dict