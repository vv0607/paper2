"""
体素去噪模块 - 不写新网络，只用滤波 + 调用CPFE
位置: pcdet/datasets/processor/voxel_denoiser.py
"""

import numpy as np
import torch
from scipy import stats

class VoxelDenoiser:
    """
    体素去噪器 - 三种无网络滤波方法
    1. 体素统计滤波 (SOR/ROR)
    2. 跨域一致性滤波
    3. CPFE置信度重加权
    """
    
    def __init__(self, config):
        self.config = config
        
        # SOR参数
        self.use_sor = config.get('USE_SOR', True)
        self.sor_neighbors = config.get('SOR_NEIGHBORS', 20)
        self.sor_std_ratio = config.get('SOR_STD_RATIO', 2.0)
        
        # ROR参数
        self.use_ror = config.get('USE_ROR', True)
        self.ror_neighbors = config.get('ROR_NEIGHBORS', 6)
        self.ror_min_points = config.get('ROR_MIN_POINTS', 2)
        
        # 跨域一致性参数
        self.use_cross_domain = config.get('USE_CROSS_DOMAIN_FILTER', True)
        self.depth_thresh = config.get('DEPTH_CONSISTENCY_THRESH', 0.6)
        self.min_valid_ratio = config.get('MIN_LIDAR_VALID_RATIO', 0.3)
        
        # CPFE置信度参数
        self.use_cpfe = config.get('USE_CPFE_CONFIDENCE', False)
        self.cpfe_topk_ratio = config.get('CPFE_TOPK_RATIO', 0.7)
        self.cpfe_min_conf = config.get('CPFE_MIN_CONFIDENCE', 0.3)
        
        self.cpfe_module = None
        if self.use_cpfe:
            self._init_cpfe_module()
    
    def _init_cpfe_module(self):
        """初始化CPFE模块（浅层CPConv用于置信度估计）"""
        try:
            # 这里需要从SFD项目中导入CPConv模块
            # 你需要将SFD的CPConv代码复制到项目中
            # from ..model_utils.cpconv import CPConvBlock
            # self.cpfe_module = CPConvBlock(in_channels=13, out_channels=32)
            print("[VoxelDenoiser] CPFE module initialized (placeholder)")
        except Exception as e:
            print(f"[VoxelDenoiser] Warning: Failed to init CPFE: {e}")
            self.use_cpfe = False
    
    def __call__(self, voxels, voxel_coords, num_points, points_13d, lidar_valid=None):
        """
        对体素化后的点云进行去噪
        
        Args:
            voxels: (M, max_points, 13) 体素点特征
            voxel_coords: (M, 4) 体素坐标 [batch_id, z, y, x]
            num_points: (M,) 每个体素的点数
            points_13d: (N, 14) 原始13D点云 [batch_id, x,y,z,r,g,b,depth,u,v,xl,yl,zl,I]
            lidar_valid: (N, 2) LiDAR匹配掩码 [batch_id, valid]
        
        Returns:
            filtered_voxels: 过滤后的体素
            filtered_coords: 过滤后的坐标
            filtered_num_points: 过滤后的点数
            keep_mask: (M,) 保留的体素掩码
        """
        M = voxels.shape[0]
        keep_mask = np.ones(M, dtype=np.bool_)
        
        # 1. 体素统计滤波 (SOR)
        if self.use_sor:
            sor_mask = self._statistical_outlier_removal(
                voxels, voxel_coords, num_points
            )
            keep_mask &= sor_mask
        
        # 2. 半径离群点滤波 (ROR)
        if self.use_ror:
            ror_mask = self._radius_outlier_removal(
                voxels, voxel_coords, num_points
            )
            keep_mask &= ror_mask
        
        # 3. 跨域一致性滤波
        if self.use_cross_domain and lidar_valid is not None:
            cross_mask = self._cross_domain_consistency_filter(
                voxels, voxel_coords, num_points, points_13d, lidar_valid
            )
            keep_mask &= cross_mask
        
        # 4. CPFE置信度重加权
        if self.use_cpfe and self.cpfe_module is not None:
            cpfe_mask = self._cpfe_confidence_filter(
                voxels, voxel_coords, num_points
            )
            keep_mask &= cpfe_mask
        
        # 应用掩码
        filtered_voxels = voxels[keep_mask]
        filtered_coords = voxel_coords[keep_mask]
        filtered_num_points = num_points[keep_mask]
        
        return filtered_voxels, filtered_coords, filtered_num_points, keep_mask
    
    def _statistical_outlier_removal(self, voxels, voxel_coords, num_points):
        """
        体素内统计离群点移除 (SOR)
        基于体素内点到均值距离的z-score
        """
        M = voxels.shape[0]
        keep_mask = np.ones(M, dtype=np.bool_)
        
        for i in range(M):
            n_pts = num_points[i]
            if n_pts < 3:
                continue
            
            # 提取体素内的点 (只用xyz)
            pts = voxels[i, :n_pts, :3]  # (n_pts, 3)
            
            # 计算到均值的距离
            mean_pt = pts.mean(axis=0)
            distances = np.linalg.norm(pts - mean_pt, axis=1)
            
            # z-score过滤
            if len(distances) > 1:
                mean_dist = distances.mean()
                std_dist = distances.std()
                if std_dist > 0:
                    z_scores = np.abs((distances - mean_dist) / std_dist)
                    # 如果体素内大部分点是离群点，则移除整个体素
                    outlier_ratio = (z_scores > self.sor_std_ratio).sum() / n_pts
                    if outlier_ratio > 0.5:
                        keep_mask[i] = False
        
        return keep_mask
    
    def _radius_outlier_removal(self, voxels, voxel_coords, num_points):
        """
        半径离群点移除 (ROR)
        检查体素邻接体素的占据情况
        """
        M = voxels.shape[0]
        keep_mask = np.ones(M, dtype=np.bool_)
        
        # 构建体素占据字典 (batch_id -> set of (z, y, x))
        voxel_dict = {}
        for i in range(M):
            batch_id = voxel_coords[i, 0]
            coord = tuple(voxel_coords[i, 1:])
            if batch_id not in voxel_dict:
                voxel_dict[batch_id] = set()
            voxel_dict[batch_id].add(coord)
        
        # 检查每个体素的邻居
        neighbor_offsets = [
            (-1, 0, 0), (1, 0, 0),
            (0, -1, 0), (0, 1, 0),
            (0, 0, -1), (0, 0, 1)
        ]  # 6邻接
        
        for i in range(M):
            batch_id = voxel_coords[i, 0]
            z, y, x = voxel_coords[i, 1:]
            
            # 计算有多少邻居体素存在
            neighbor_count = 0
            for dz, dy, dx in neighbor_offsets:
                neighbor_coord = (z + dz, y + dy, x + dx)
                if neighbor_coord in voxel_dict.get(batch_id, set()):
                    neighbor_count += 1
            
            # 如果邻居太少，认为是孤立体素
            if neighbor_count < self.ror_min_points:
                keep_mask[i] = False
        
        return keep_mask
    
    def _cross_domain_consistency_filter(self, voxels, voxel_coords, num_points, 
                                        points_13d, lidar_valid):
        """
        跨域一致性滤波
        检查体素内伪点云与LiDAR点云的深度一致性
        """
        M = voxels.shape[0]
        keep_mask = np.ones(M, dtype=np.bool_)
        
        # 将lidar_valid转换为字典便于查找
        if lidar_valid.shape[0] == 0:
            return keep_mask
        
        for i in range(M):
            n_pts = num_points[i]
            if n_pts < 2:
                continue
            
            # 提取体素内点的深度和LiDAR深度
            depth_pseudo = voxels[i, :n_pts, 6]  # depth字段
            z_lidar = voxels[i, :n_pts, 11]      # zl字段
            
            # 计算一致性
            depth_diff = np.abs(depth_pseudo - z_lidar)
            median_diff = np.median(depth_diff)
            
            # 如果中位数差异过大，移除该体素
            if median_diff > self.depth_thresh:
                keep_mask[i] = False
                continue
            
            # 检查LiDAR匹配率
            # 这需要知道体素内哪些点有LiDAR匹配
            # 简化实现：检查z_lidar是否非零
            valid_lidar_ratio = (np.abs(z_lidar) > 0.01).sum() / n_pts
            if valid_lidar_ratio < self.min_valid_ratio:
                # 降权而非完全移除
                keep_mask[i] = np.random.rand() < valid_lidar_ratio
        
        return keep_mask
    
    def _cpfe_confidence_filter(self, voxels, voxel_coords, num_points):
        """
        CPFE置信度滤波
        使用CPConv模块估计伪点置信度，保留Top-k%
        
        注意：这是占位实现，需要实际的CPFE模块
        """
        M = voxels.shape[0]
        keep_mask = np.ones(M, dtype=np.bool_)
        
        # TODO: 实际实现需要调用CPFE模块
        # confidence = self.cpfe_module(voxels)
        # threshold = np.percentile(confidence, (1 - self.cpfe_topk_ratio) * 100)
        # keep_mask = confidence > threshold
        
        # 占位实现：随机保留topk%
        n_keep = int(M * self.cpfe_topk_ratio)
        indices = np.random.choice(M, n_keep, replace=False)
        keep_mask = np.zeros(M, dtype=np.bool_)
        keep_mask[indices] = True
        
        return keep_mask


class VoxelDenoiserProcessor:
    """
    数据处理器包装器，用于集成到OpenPCDet的data processor流程
    """
    
    def __init__(self, config, point_cloud_range, voxel_size):
        self.config = config
        self.enabled = config.get('ENABLED', True)
        self.denoiser = VoxelDenoiser(config) if self.enabled else None
    
    def __call__(self, data_dict):
        """
        处理函数，在transform_points_to_voxels之后调用
        
        Args:
            data_dict: 包含以下键的字典
                - voxels: (M, max_points, C)
                - voxel_coords: (M, 4)
                - voxel_num_points: (M,)
                - points: (N, C+1) [batch_id, features...]
                - lidar_valid: (N, 2) [batch_id, valid] (可选)
        
        Returns:
            data_dict: 更新后的字典
        """
        if not self.enabled or self.denoiser is None:
            return data_dict
        
        # 提取必要的数据
        voxels = data_dict.get('voxels', None)
        voxel_coords = data_dict.get('voxel_coords', None)
        num_points = data_dict.get('voxel_num_points', None)
        points = data_dict.get('points', None)
        lidar_valid = data_dict.get('lidar_valid', None)
        
        if voxels is None or voxel_coords is None:
            return data_dict
        
        # 执行去噪
        filtered_voxels, filtered_coords, filtered_num_points, keep_mask = \
            self.denoiser(voxels, voxel_coords, num_points, points, lidar_valid)
        
        # 更新数据字典
        data_dict['voxels'] = filtered_voxels
        data_dict['voxel_coords'] = filtered_coords
        data_dict['voxel_num_points'] = filtered_num_points
        data_dict['voxel_keep_mask'] = keep_mask
        
        # 记录统计信息
        if 'denoiser_stats' not in data_dict:
            data_dict['denoiser_stats'] = {}
        data_dict['denoiser_stats']['original_voxels'] = voxels.shape[0]
        data_dict['denoiser_stats']['filtered_voxels'] = filtered_voxels.shape[0]
        data_dict['denoiser_stats']['keep_ratio'] = filtered_voxels.shape[0] / max(voxels.shape[0], 1)
        
        return data_dict
