"""
基于MPCF的VoxelRCNN，添加多模态融合功能
位置: pcdet/models/detectors/voxel_rcnn_fusion.py
理由: 扩展MPCF现有的VoxelRCNN，添加图像分支和融合模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .detector3d_template import Detector3DTemplate
from ..model_utils import model_nms_utils


class VoxelRCNNFusion(Detector3DTemplate):
    """
    VoxelRCNN with image branch and fusion modules
    基于MPCF的VoxelRCNN扩展
    """
    
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg, num_class, dataset)
        
        # 构建模块（继承自Detector3DTemplate）
        self.module_list = self.build_networks()
        print("=" * 50)
        print("Module list:")
        for i, module in enumerate(self.module_list):
            print(f"  {i}: {module.__class__.__name__}")
        print("=" * 50)
        
        # 添加图像分支
        if model_cfg.get('USE_IMAGE_BRANCH', False):
            self.image_backbone = self.build_image_backbone(model_cfg.IMAGE_BACKBONE)
            self.image_fpn = self.build_image_fpn(model_cfg.IMAGE_FPN)
            
        # 添加融合模块（在backbone输出后融合）
        if model_cfg.get('USE_FUSION', False):
            self.fusion_modules = self.build_fusion_modules(model_cfg.FUSION_MODULES)
            
    def build_image_backbone(self, backbone_cfg):
        """构建图像特征提取主干"""
        backbone_type = backbone_cfg.get('NAME', 'resnet50')
        pretrained = backbone_cfg.get('PRETRAINED', True)
        
        if 'resnet' in backbone_type:
            # 使用预训练的ResNet
            if backbone_type == 'resnet50':
                backbone = torchvision.models.resnet50(pretrained=pretrained)
            elif backbone_type == 'resnet101':
                backbone = torchvision.models.resnet101(pretrained=pretrained)
            else:
                backbone = torchvision.models.resnet34(pretrained=pretrained)
                
            # 移除全连接层
            modules = list(backbone.children())[:-2]
            backbone = nn.Sequential(*modules)
            
            # 输出通道数
            if backbone_type == 'resnet50' or backbone_type == 'resnet101':
                self.image_channels = [256, 512, 1024, 2048]
            else:
                self.image_channels = [64, 128, 256, 512]
                
        return backbone
        
    def build_image_fpn(self, fpn_cfg):
        """构建FPN"""
        in_channels = fpn_cfg.get('IN_CHANNELS', self.image_channels)
        out_channels = fpn_cfg.get('OUT_CHANNELS', 256)
        
        # 横向连接
        lateral_convs = nn.ModuleList()
        for in_ch in in_channels:
            lateral_convs.append(
                nn.Conv2d(in_ch, out_channels, 1)
            )
            
        # FPN输出
        fpn_convs = nn.ModuleList()
        for _ in range(len(in_channels)):
            fpn_convs.append(
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, 3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
            
        fpn = nn.ModuleDict({
            'lateral': lateral_convs,
            'fpn': fpn_convs
        })
        
        return fpn
        
    def build_fusion_modules(self, fusion_cfg):
        """构建融合模块 - 在spatial_features上进行融合"""
        fusion_modules = nn.ModuleDict()
        
        # 简单的特征融合模块
        if fusion_cfg.get('USE_FEATURE_FUSION', True):
            # 获取3D特征和2D特征的通道数
            channels_3d = fusion_cfg.get('CHANNELS_3D', 512)
            channels_2d = fusion_cfg.get('CHANNELS_2D', 256)
            
            # 特征对齐
            fusion_modules['align_2d'] = nn.Sequential(
                nn.Conv2d(channels_2d, channels_3d, 1),
                nn.BatchNorm2d(channels_3d),
                nn.ReLU(inplace=True)
            )
            
            # 融合卷积
            fusion_modules['fusion_conv'] = nn.Sequential(
                nn.Conv2d(channels_3d * 2, channels_3d, 3, padding=1),
                nn.BatchNorm2d(channels_3d),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels_3d, channels_3d, 3, padding=1),
                nn.BatchNorm2d(channels_3d),
                nn.ReLU(inplace=True)
            )
            
        return fusion_modules
        
    def extract_image_features(self, images):
        """提取图像特征"""
        # 通过主干网络
        features = []
        x = images
        
        # ResNet的各个阶段
        for i, module in enumerate(self.image_backbone):
            x = module(x)
            if i >= 4:  # 从layer1开始
                features.append(x)
                
        # FPN处理
        fpn_features = []
        
        # 横向连接
        for i, feat in enumerate(features):
            lateral = self.image_fpn['lateral'][i](feat)
            fpn_features.append(lateral)
            
        # 自顶向下
        for i in range(len(fpn_features) - 2, -1, -1):
            # 上采样
            upsampled = F.interpolate(
                fpn_features[i+1],
                size=fpn_features[i].shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            fpn_features[i] = fpn_features[i] + upsampled
            
        # FPN输出
        for i in range(len(fpn_features)):
            fpn_features[i] = self.image_fpn['fpn'][i](fpn_features[i])
            
        return fpn_features
        
    def forward(self, batch_dict):
        """
        前向传播
        Args:
            batch_dict: MPCF格式的数据字典
        """
        # 如果有图像输入，提取图像特征
        image_features = None
        if hasattr(self, 'image_backbone') and 'images' in batch_dict:
            image_features = self.extract_image_features(batch_dict['images'])
            batch_dict['image_features'] = image_features
            
        # 逐个模块前向传播
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)
            
            # 在3D backbone输出后进行融合
            if cur_module.__class__.__name__ in ['VoxelBackBone8x', 'VoxelBackBone8xFocal']:
                if hasattr(self, 'fusion_modules') and image_features is not None:
                    batch_dict = self.apply_spatial_fusion(batch_dict, image_features)
                
        # 后处理
        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            
            # 从 tb_dict 中获取各项损失
            loss_rpn = tb_dict.get('loss_rpn', loss)  # 如果没有就用总loss
            loss_rcnn = tb_dict.get('loss_rcnn', torch.tensor(0.0).cuda())
            
            ret_dict = {
                'loss': loss,
                'loss_rpn': loss_rpn,
                'loss_rcnn': loss_rcnn
            }
            return ret_dict, tb_dict, disp_dict
            
    def apply_spatial_fusion(self, batch_dict, image_features):
        """
        在spatial_features上应用融合
        spatial_features: (B, C, H, W) - 3D特征投影到BEV
        """
        if 'spatial_features' not in batch_dict:
            return batch_dict
            
        spatial_features_3d = batch_dict['spatial_features']  # (B, C, H, W)
        
        # 选择合适分辨率的图像特征（通常选择FPN的中间层）
        image_feat = image_features[1]  # 选择第2层FPN特征
        
        # 调整图像特征大小以匹配spatial_features
        if image_feat.shape[-2:] != spatial_features_3d.shape[-2:]:
            image_feat = F.interpolate(
                image_feat,
                size=spatial_features_3d.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
        
        # 对齐通道数
        if 'align_2d' in self.fusion_modules:
            image_feat = self.fusion_modules['align_2d'](image_feat)
        
        # 特征融合
        if 'fusion_conv' in self.fusion_modules:
            # 拼接
            fused = torch.cat([spatial_features_3d, image_feat], dim=1)
            # 融合卷积
            fused = self.fusion_modules['fusion_conv'](fused)
            # 残差连接
            batch_dict['spatial_features'] = spatial_features_3d + fused
        else:
            # 简单相加
            batch_dict['spatial_features'] = spatial_features_3d + image_feat
            
        return batch_dict
        
    def get_training_loss(self):
        """获取训练损失"""
        disp_dict = {}
        
        # 调用各模块的损失函数
        loss_rpn, tb_dict = self.dense_head.get_loss()
        loss_rcnn, tb_dict_rcnn = self.roi_head.get_loss(tb_dict)
        
        loss = loss_rpn + loss_rcnn
        return loss, tb_dict_rcnn, disp_dict