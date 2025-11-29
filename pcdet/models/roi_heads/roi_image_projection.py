import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align


class ROIImageProjection(nn.Module):
    """将3D ROI投影到图像并提取2D特征"""
    
    def __init__(self, image_feature_dim=256, output_dim=256, 
                 roi_size=7, use_pyramid=True):
        super().__init__()
        
        self.image_feature_dim = image_feature_dim
        self.output_dim = output_dim
        self.roi_size = roi_size
        self.use_pyramid = use_pyramid
        
        # 特征变换
        if image_feature_dim != output_dim:
            self.transform = nn.Sequential(
                nn.Linear(image_feature_dim, output_dim),
                nn.ReLU(inplace=True)
            )
        else:
            self.transform = nn.Identity()
    
    def forward(self, image_features, rois, batch_dict):
        """
        Args:
            image_features: dict of multi-scale features
                {'p2': [B,256,H/4,W/4], 'p3': [B,256,H/8,W/8], ...}
            rois: [N, 7+1] (batch_idx, x, y, z, w, l, h, ry)
            batch_dict: 包含calib等信息
        Returns:
            [N, output_dim] ROI的图像特征
        """
        batch_size = len(batch_dict['images'])
        num_rois = rois.shape[0]
        
        # 1. 将3D ROI投影到2D
        roi_boxes_2d = self.project_rois_to_image(
            rois, batch_dict
        )  # [N, 5] (batch_idx, x1, y1, x2, y2)
        
        # 2. 从图像特征金字塔中提取特征
        if self.use_pyramid:
            # 根据ROI大小选择合适的特征层
            roi_features = self.extract_pyramid_features(
                image_features, roi_boxes_2d
            )
        else:
            # 只用一个特征层
            roi_features = self.extract_single_features(
                image_features['p3'], roi_boxes_2d
            )
        
        # 3. 池化到向量
        roi_features = F.adaptive_avg_pool2d(
            roi_features, (1, 1)
        ).squeeze(-1).squeeze(-1)  # [N, image_feature_dim]
        
        # 4. 变换到目标维度
        roi_features = self.transform(roi_features)  # [N, output_dim]
        
        return roi_features
    
    def project_rois_to_image(self, rois, batch_dict):
        """
        将3D ROI投影到图像平面
        
        Args:
            rois: [N, 7+1] (batch_idx, x, y, z, w, l, h, ry)
            batch_dict: 包含calib信息
        Returns:
            [N, 5] (batch_idx, x1, y1, x2, y2)
        """
        batch_idx = rois[:, 0].long()
        rois_3d = rois[:, 1:]  # [N, 7]
        
        # 获取8个角点
        corners_3d = self.boxes_to_corners_3d(rois_3d)  # [N, 8, 3]
        
        # 投影到图像
        roi_boxes_2d = []
        for i in range(len(corners_3d)):
            # 获取对应的calib
            calib = batch_dict['calib'][batch_idx[i]]
            
            # 投影
            corners_2d = self.project_to_image(
                corners_3d[i], calib
            )  # [8, 2]
            
            # 计算边界框
            x1 = corners_2d[:, 0].min()
            y1 = corners_2d[:, 1].min()
            x2 = corners_2d[:, 0].max()
            y2 = corners_2d[:, 1].max()
            
            # 裁剪到图像范围内
            img_h, img_w = batch_dict['images'].shape[2:]
            x1 = torch.clamp(x1, 0, img_w - 1)
            y1 = torch.clamp(y1, 0, img_h - 1)
            x2 = torch.clamp(x2, 0, img_w - 1)
            y2 = torch.clamp(y2, 0, img_h - 1)
            
            roi_boxes_2d.append([batch_idx[i], x1, y1, x2, y2])
        
        return torch.stack([
            torch.tensor(box, device=rois.device, dtype=torch.float32)
            for box in roi_boxes_2d
        ])
    
    def boxes_to_corners_3d(self, boxes):
        """
        将3D框转换为8个角点
        
        Args:
            boxes: [N, 7] (x, y, z, w, l, h, ry)
        Returns:
            [N, 8, 3] 8个角点坐标
        """
        x, y, z = boxes[:, 0], boxes[:, 1], boxes[:, 2]
        w, l, h = boxes[:, 3], boxes[:, 4], boxes[:, 5]
        ry = boxes[:, 6]
        
        # 在局部坐标系中的8个角点
        x_corners = torch.stack([
            w/2, w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2
        ], dim=0)  # [8]
        y_corners = torch.stack([
            -h/2, -h/2, -h/2, -h/2, h/2, h/2, h/2, h/2
        ], dim=0)
        z_corners = torch.stack([
            l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2, l/2
        ], dim=0)
        
        # 旋转
        cosa = torch.cos(ry)
        sina = torch.sin(ry)
        
        x_corners = x_corners[None, :].expand(len(boxes), -1)
        z_corners = z_corners[None, :].expand(len(boxes), -1)
        
        x_rot = cosa[:, None] * x_corners + sina[:, None] * z_corners
        z_rot = -sina[:, None] * x_corners + cosa[:, None] * z_corners
        
        # 平移到世界坐标
        x_corners = x_rot + x[:, None]
        y_corners = y_corners[None, :].expand(len(boxes), -1) + y[:, None]
        z_corners = z_rot + z[:, None]
        
        corners = torch.stack([x_corners, y_corners, z_corners], dim=2)
        return corners  # [N, 8, 3]
    
    def project_to_image(self, points_3d, calib):
        """
        将3D点投影到图像
        
        Args:
            points_3d: [N, 3] 3D点
            calib: 标定矩阵字典
        Returns:
            [N, 2] 图像坐标
        """
        # 转换到相机坐标系
        pts_lidar = points_3d
        pts_rect = calib['Tr_velo_to_cam'] @ torch.cat([
            pts_lidar, 
            torch.ones(len(pts_lidar), 1, device=pts_lidar.device)
        ], dim=1).T  # [4, N]
        pts_rect = pts_rect[:3].T  # [N, 3]
        
        # 投影到图像
        pts_2d = calib['P2'] @ torch.cat([
            pts_rect,
            torch.ones(len(pts_rect), 1, device=pts_rect.device)
        ], dim=1).T  # [3, N]
        
        pts_2d = pts_2d[:2] / pts_2d[2:3]  # [2, N]
        return pts_2d.T  # [N, 2]
    
    def extract_pyramid_features(self, features_dict, roi_boxes):
        """从特征金字塔提取ROI特征"""
        # 简化版：只用p3层
        return roi_align(
            features_dict['p3'],
            roi_boxes,
            output_size=(self.roi_size, self.roi_size),
            spatial_scale=1.0 / 8,  # p3的下采样倍数
            sampling_ratio=2
        )
    
    def extract_single_features(self, features, roi_boxes):
        """从单一特征层提取ROI特征"""
        return roi_align(
            features,
            roi_boxes,
            output_size=(self.roi_size, self.roi_size),
            spatial_scale=1.0 / 8,
            sampling_ratio=2
        )