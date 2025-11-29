from functools import partial

import numpy as np
from skimage import transform

from ...utils import box_utils, common_utils

tv = None
try:
    import cumm.tensorview as tv
except:
    pass


class VoxelGeneratorWrapper():
    def __init__(self, vsize_xyz, coors_range_xyz, num_point_features, max_num_points_per_voxel, max_num_voxels):
        try:
            from spconv.utils import VoxelGeneratorV2 as VoxelGenerator
            self.spconv_ver = 1
        except:
            try:
                from spconv.utils import VoxelGenerator
                self.spconv_ver = 1
            except:
                from spconv.utils import Point2VoxelCPU3d as VoxelGenerator
                self.spconv_ver = 2

        if self.spconv_ver == 1:
            self._voxel_generator = VoxelGenerator(
                voxel_size=vsize_xyz,
                point_cloud_range=coors_range_xyz,
                max_num_points=max_num_points_per_voxel,
                max_voxels=max_num_voxels
            )
        else:
            self._voxel_generator = VoxelGenerator(
                vsize_xyz=vsize_xyz,
                coors_range_xyz=coors_range_xyz,
                num_point_features=num_point_features,
                max_num_points_per_voxel=max_num_points_per_voxel,
                max_num_voxels=max_num_voxels
            )

    def generate(self, points):
        if self.spconv_ver == 1:
            voxel_output = self._voxel_generator.generate(points)
            if isinstance(voxel_output, dict):
                voxels, coordinates, num_points = \
                    voxel_output['voxels'], voxel_output['coordinates'], voxel_output['num_points_per_voxel']
            else:
                voxels, coordinates, num_points = voxel_output
        else:
            assert tv is not None, f"Unexpected error, library: 'cumm' wasn't imported properly."
            voxel_output = self._voxel_generator.point_to_voxel(tv.from_numpy(points))
            tv_voxels, tv_coordinates, tv_num_points = voxel_output
            voxels = tv_voxels.numpy()
            coordinates = tv_coordinates.numpy()
            num_points = tv_num_points.numpy()
        return voxels, coordinates, num_points

class DataProcessor(object):
    def __init__(self, processor_configs, point_cloud_range, training, num_point_features):
        self.point_cloud_range = point_cloud_range
        self.training = training
        self.num_point_features = num_point_features
        self.mode = 'train' if training else 'test'
        self.grid_size = self.voxel_size = None
        self.data_processor_queue = []

        self.voxel_generator = None

        for cur_cfg in processor_configs:
            cur_processor = getattr(self, cur_cfg.NAME)(config=cur_cfg)
            self.data_processor_queue.append(cur_processor)

    def mask_points_and_boxes_outside_range(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.mask_points_and_boxes_outside_range, config=config)

        if data_dict.get('points', None) is not None:
            mask = common_utils.mask_points_by_range(data_dict['points'], self.point_cloud_range)
            data_dict['points'] = data_dict['points'][mask]

        if data_dict.get('gt_boxes', None) is not None and config.REMOVE_OUTSIDE_BOXES and self.training:
            mask = box_utils.mask_boxes_outside_range_numpy(
                data_dict['gt_boxes'], self.point_cloud_range, min_num_corners=config.get('min_num_corners', 1)
            )
            data_dict['gt_boxes'] = data_dict['gt_boxes'][mask]
        return data_dict

    def shuffle_points(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.shuffle_points, config=config)

        if config.SHUFFLE_ENABLED[self.mode]:
            points = data_dict['points']
            shuffle_idx = np.random.permutation(points.shape[0])
            points = points[shuffle_idx]
            data_dict['points'] = points

        return data_dict

    def transform_points_to_voxels(self, data_dict=None, config=None):
        if data_dict is None:
            grid_size = (self.point_cloud_range[3:6] - self.point_cloud_range[0:3]) / np.array(config.VOXEL_SIZE)
            self.grid_size = np.round(grid_size).astype(np.int64)
            self.voxel_size = config.VOXEL_SIZE
            return partial(self.transform_points_to_voxels, config=config)

        if self.voxel_generator is None:
            self.voxel_generator = VoxelGeneratorWrapper(
                vsize_xyz=config.VOXEL_SIZE,
                coors_range_xyz=self.point_cloud_range,
                num_point_features=self.num_point_features,
                max_num_points_per_voxel=config.MAX_POINTS_PER_VOXEL,
                max_num_voxels=config.MAX_NUMBER_OF_VOXELS[self.mode],
            )

            points = data_dict['points']
            voxel_output = self.voxel_generator.generate(points)
            voxels, coordinates, num_points = voxel_output

            if not data_dict['use_lead_xyz']:
                voxels = voxels[..., 3:]

            data_dict['voxels'] = voxels
            data_dict['voxel_coords'] = coordinates
            data_dict['voxel_num_points'] = num_points
        return data_dict

    def sample_points(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.sample_points, config=config)

        num_points = config.NUM_POINTS[self.mode]
        if num_points == -1:
            return data_dict

        points = data_dict['points']
        if num_points < len(points):
            pts_depth = np.linalg.norm(points[:, 0:3], axis=1)
            pts_near_flag = pts_depth < 40.0
            far_idxs_choice = np.where(pts_near_flag == 0)[0]
            near_idxs = np.where(pts_near_flag == 1)[0]
            near_idxs_choice = np.random.choice(near_idxs, num_points - len(far_idxs_choice), replace=False)
            choice = []
            if num_points > len(far_idxs_choice):
                near_idxs_choice = np.random.choice(near_idxs, num_points - len(far_idxs_choice), replace=False)
                choice = np.concatenate((near_idxs_choice, far_idxs_choice), axis=0) \
                    if len(far_idxs_choice) > 0 else near_idxs_choice
            else: 
                choice = np.arange(0, len(points), dtype=np.int32)
                choice = np.random.choice(choice, num_points, replace=False)
            np.random.shuffle(choice)
        else:
            choice = np.arange(0, len(points), dtype=np.int32)
            if num_points > len(points):
                extra_choice = np.random.choice(choice, num_points - len(points), replace=False)
                choice = np.concatenate((choice, extra_choice), axis=0)
            np.random.shuffle(choice)
        data_dict['points'] = points[choice]
        return data_dict
    def shuffle_points_custom(self, data_dict=None, config=None):
            """打乱点云，同步 lidar_valid"""
            if data_dict is None:
                return partial(self.shuffle_points_custom, config=config)
            if config.SHUFFLE_ENABLED[self.mode]:
                points = data_dict['points']
                shuffle_idx = np.random.permutation(points.shape[0])
                data_dict['points'] = points[shuffle_idx]
                if 'lidar_valid' in data_dict and data_dict['lidar_valid'] is not None:
                    lidar_valid = data_dict['lidar_valid']
                    if len(lidar_valid) == len(points):
                        data_dict['lidar_valid'] = lidar_valid[shuffle_idx]
                    else:
                        data_dict['lidar_valid'] = np.ones(len(points), dtype=bool)
            return data_dict

    def sample_points_custom(self, data_dict=None, config=None):
        """采样点云，同步 lidar_valid"""
        if data_dict is None:
            return partial(self.sample_points_custom, config=config)
        num_points = config.NUM_POINTS[self.mode]
        if num_points == -1:
            return data_dict
        points = data_dict['points']
        lidar_valid = data_dict.get('lidar_valid', None)
        has_valid_lidar_valid = False
        if lidar_valid is not None:
            if len(lidar_valid) == len(points):
                has_valid_lidar_valid = True
            else:
                lidar_valid = np.ones(len(points), dtype=bool)
                has_valid_lidar_valid = True
        if num_points < len(points):
            pts_depth = np.linalg.norm(points[:, 0:3], axis=1)
            pts_near_flag = pts_depth < 40.0
            far_idxs_choice = np.where(pts_near_flag == 0)[0]
            near_idxs = np.where(pts_near_flag == 1)[0]
            if num_points > len(far_idxs_choice):
                near_idxs_choice = np.random.choice(near_idxs, num_points - len(far_idxs_choice), replace=False)
                choice = np.concatenate((near_idxs_choice, far_idxs_choice), axis=0) \
                    if len(far_idxs_choice) > 0 else near_idxs_choice
            else: 
                choice = np.random.choice(np.arange(len(points)), num_points, replace=False)
            np.random.shuffle(choice)
        else:
            choice = np.arange(len(points))
            if num_points > len(points):
                extra_choice = np.random.choice(choice, num_points - len(points), replace=False)
                choice = np.concatenate((choice, extra_choice), axis=0)
            np.random.shuffle(choice)
        data_dict['points'] = points[choice]
        if has_valid_lidar_valid:
            data_dict['lidar_valid'] = lidar_valid[choice]
        return data_dict
    def mask_points_and_boxes_outside_range_custom(self, data_dict=None, config=None):
            """过滤超出范围的点和框"""
            if data_dict is None:
                return partial(self.mask_points_and_boxes_outside_range_custom, config=config)

            if data_dict.get('points', None) is None:
                return data_dict
            
            # ✅ 使用 self.point_cloud_range
            point_cloud_range = self.point_cloud_range
            points = data_dict['points']
            
            # 检查 lidar_valid 长度
            lidar_valid = data_dict.get('lidar_valid', None)
            has_valid_lidar_valid = False
            
            if lidar_valid is not None:
                if len(lidar_valid) == len(points):
                    has_valid_lidar_valid = True
                else:
                    lidar_valid = np.ones(len(points), dtype=bool)
                    has_valid_lidar_valid = True
                    data_dict['lidar_valid'] = lidar_valid
            
            # 范围掩码
            mask = ((points[:, 0] >= point_cloud_range[0]) & (points[:, 0] <= point_cloud_range[3]) &
                    (points[:, 1] >= point_cloud_range[1]) & (points[:, 1] <= point_cloud_range[4]) &
                    (points[:, 2] >= point_cloud_range[2]) & (points[:, 2] <= point_cloud_range[5]))
            
            data_dict['points'] = points[mask]
            if has_valid_lidar_valid:
                data_dict['lidar_valid'] = lidar_valid[mask]
            
            # 过滤 gt_boxes - ✅ 使用 config.REMOVE_OUTSIDE_BOXES
            if data_dict.get('gt_boxes', None) is not None and config.REMOVE_OUTSIDE_BOXES and self.training:
                gt_boxes = data_dict['gt_boxes']
                mask_boxes = ((gt_boxes[:, 0] >= point_cloud_range[0]) & 
                            (gt_boxes[:, 0] <= point_cloud_range[3]) &
                            (gt_boxes[:, 1] >= point_cloud_range[1]) & 
                            (gt_boxes[:, 1] <= point_cloud_range[4]) &
                            (gt_boxes[:, 2] >= point_cloud_range[2]) & 
                            (gt_boxes[:, 2] <= point_cloud_range[5]))
                data_dict['gt_boxes'] = gt_boxes[mask_boxes]
            
            return data_dict
    # ============ 🔥 核心修改：支持13D点云的体素化 ============
    def transform_points_to_voxels_valid(self, data_dict=None, config=None):
            """
            体素化方法 - 支持4D LiDAR和13D点云
            修复版：为 FocalConv 提供 7 维特征
            
            对于13D点云：
            - 提取 [x,y,z,r,g,b,I] 共7维
            - 体素化后保留相对坐标 + 特征，共7维
            
            对于4D点云：
            - 使用 [x,y,z,I]
            - 体素化后保留相对坐标 + I，共4维
            """
            if data_dict is None:
                grid_size = (self.point_cloud_range[3:6] - self.point_cloud_range[0:3]) / np.array(config.VOXEL_SIZE)
                self.grid_size = np.round(grid_size).astype(np.int64)
                self.voxel_size = config.VOXEL_SIZE
                self.max_voxels = config.MAX_NUMBER_OF_VOXELS[self.mode]
                return partial(self.transform_points_to_voxels_valid, config=config)

            points = data_dict['points']
            
            # ✅ 处理不同维度 - 保留7维特征
            if points.shape[1] == 13:
                # ✅ 保留7维：xyz + rgb + intensity
                points_for_voxel = np.concatenate([
                    points[:, :3],      # xyz (3)
                    points[:, 3:6],     # rgb (3)
                    points[:, 12:13]    # intensity (1)
                ], axis=1)
                num_point_features = 7
                if np.random.rand() < 0.01:  # 1%概率打印
                    print(f"[DEBUG] 13D → 7D: {points.shape} → {points_for_voxel.shape}")
            elif points.shape[1] == 4:
                # ✅ 3维(编码器只输出xyz): 添加假的intensity
                points_for_voxel = points
                num_point_features = 4
                print(f"[DEBUG] 3D → 4D (added fake intensity): {points.shape} → {points_for_voxel.shape}")
            elif points.shape[1] >= 4:
                # 4维或更多: 取前4维
                points_for_voxel = points[:, :4]
                num_point_features = 4
                print(f"[DEBUG] {points.shape[1]}D → 4D: {points.shape} → {points_for_voxel.shape}")
            else:
                raise ValueError(f"Unexpected point dimension: {points.shape[1]}")
            
            # 创建体素生成器
            if self.voxel_generator is None:
                self.voxel_generator = VoxelGeneratorWrapper(
                    vsize_xyz=config.VOXEL_SIZE,
                    coors_range_xyz=self.point_cloud_range,
                    num_point_features=num_point_features,
                    max_num_points_per_voxel=config.MAX_POINTS_PER_VOXEL,
                    max_num_voxels=config.MAX_NUMBER_OF_VOXELS[self.mode],
                )
            
            # 体素化
            voxel_output = self.voxel_generator.generate(points_for_voxel)
            voxels, coordinates, num_points = voxel_output
            
            print(f"[DEBUG] Final voxels shape: {voxels.shape}")
            
            data_dict['voxels'] = voxels
            data_dict['voxel_coords'] = coordinates
            data_dict['voxel_num_points'] = num_points
            
            return data_dict
    
    # ============ 🔥 新增：伪点云体素化方法 ============
    def transform_points_to_voxels_pseudo(self, data_dict=None, config=None):
        """伪点云体素化"""
        if data_dict is None:
            return partial(self.transform_points_to_voxels_pseudo, config=config)
        
        if 'points_pseudo' not in data_dict or data_dict['points_pseudo'] is None:
            return data_dict
        
        # 🔥 关键：为伪点云创建单独的体素生成器
        if not hasattr(self, 'voxel_generator_pseudo') or self.voxel_generator_pseudo is None:
            num_features_pseudo = config.get('NUM_POINT_FEATURES_PSEUDO', 9)
            
            self.voxel_generator_pseudo = VoxelGeneratorWrapper(
                vsize_xyz=config.VOXEL_SIZE,
                coors_range_xyz=self.point_cloud_range,
                num_point_features=num_features_pseudo,  # 9维
                max_num_points_per_voxel=config.MAX_POINTS_PER_VOXEL,
                max_num_voxels=config.MAX_NUMBER_OF_VOXELS[self.mode],
            )
        
        points_pseudo = data_dict['points_pseudo']
        voxel_output_pseudo = self.voxel_generator_pseudo.generate(points_pseudo)
        voxels_pseudo, coordinates_pseudo, num_points_pseudo = voxel_output_pseudo
        
        # 移除xyz，保留i+rgb+uv (6维)
        voxels_pseudo = voxels_pseudo[..., 3:]
        
        print(f"[DEBUG] Pseudo voxels shape after removing xyz: {voxels_pseudo.shape}")
        
        data_dict['voxels_pseudo'] = voxels_pseudo
        data_dict['voxel_coords_pseudo'] = coordinates_pseudo
        data_dict['voxel_num_points_pseudo'] = num_points_pseudo
        
        return data_dict
    
    def grid_sample_points_pseudo(self, data_dict=None, config=None):
        """伪点云网格采样(降采样)"""
        if data_dict is None:
            return partial(self.grid_sample_points_pseudo, config=config)

        if 'points_pseudo' not in data_dict or data_dict['points_pseudo'] is None:
            return data_dict
        
        max_distance = config.MAX_DISTANCE
        points = data_dict['points_pseudo']
        
        num_features = points.shape[1]
        dist_mask = points[:, 0] < max_distance
        
        if num_features >= 9:
            col_mask = (points[:, 7] % 2 == 0) & dist_mask
            row_mask = (points[:, 8] % 2 == 0) & dist_mask
        elif num_features >= 7:
            col_mask = (points[:, 5] % 2 == 0) & dist_mask
            row_mask = (points[:, 6] % 2 == 0) & dist_mask
        else:
            print(f"WARNING: points_pseudo has only {num_features} features, using distance mask only")
            sample_mask = dist_mask
            data_dict['points_pseudo'] = points[sample_mask]
            return data_dict
        
        ignore_mask = col_mask | row_mask
        sample_mask = ~ignore_mask
        data_dict['points_pseudo'] = points[sample_mask]
        
        return data_dict

    # ============ 🆕 新增：体素去噪方法 ============
    def voxel_denoiser(self, data_dict=None, config=None):
        """
        体素化后的去噪处理
        支持三种无网络滤波方法：
        1. SOR (统计离群点移除)
        2. ROR (半径离群点移除)
        3. 跨域一致性滤波
        
        注意:这个方法只处理体素级别的数据,不处理点级别的lidar_valid
        """
        if data_dict is None:
            # 初始化时保存配置
            return partial(self.voxel_denoiser, config=config)
        
        # 检查是否启用
        if not config.get('ENABLED', False):
            return data_dict
        
        # 检查是否有体素数据
        if 'voxels' not in data_dict or 'voxel_coords' not in data_dict:
            return data_dict
        
        voxels = data_dict['voxels']  # (N, max_points, C)
        voxel_coords = data_dict['voxel_coords']  # (N, 4) [batch_idx, z, y, x]
        voxel_num_points = data_dict.get('voxel_num_points', None)
        
        # 🔥 关键修改:不处理 lidar_valid!
        # lidar_valid 是点级别的数据,应该在 CPFE+VNN 分支中直接从 points 读取
        # 体素去噪只处理体素级别的数据
        
        # 初始化保留掩码
        keep_mask = np.ones(len(voxels), dtype=bool)
        
        # 1. SOR滤波(统计离群点移除)
        if config.get('USE_SOR', False):
            sor_mask = self._statistical_outlier_removal(
                voxel_coords, 
                neighbors=config.get('SOR_NEIGHBORS', 20),
                std_ratio=config.get('SOR_STD_RATIO', 2.0)
            )
            keep_mask &= sor_mask
            if not config.get('SILENT', True):
                print(f"[Denoiser] SOR kept: {sor_mask.sum()}/{len(sor_mask)} ({sor_mask.mean()*100:.1f}%)")
        
        # 2. ROR滤波(半径离群点移除)
        if config.get('USE_ROR', False):
            ror_mask = self._radius_outlier_removal(
                voxel_coords,
                min_neighbors=config.get('ROR_MIN_NEIGHBORS', 2),
                search_radius=1  # 搜索1个体素邻域(6-邻接)
            )
            keep_mask &= ror_mask
            if not config.get('SILENT', True):
                print(f"[Denoiser] ROR kept: {ror_mask.sum()}/{len(ror_mask)} ({ror_mask.mean()*100:.1f}%)")
        
        # 3. 跨域一致性滤波
        # 注意:这个需要点级别的lidar_valid,所以在体素级别暂时不实现
        # 可以在CPFE+VNN分支中对点云进行过滤
        if config.get('USE_CROSS_DOMAIN_FILTER', False):
            if not config.get('SILENT', True):
                print(f"[Denoiser] Cross-domain filter skipped (requires point-level data)")
        
        # 应用过滤
        if keep_mask.sum() < len(keep_mask):
            data_dict['voxels'] = voxels[keep_mask]
            data_dict['voxel_coords'] = voxel_coords[keep_mask]
            if voxel_num_points is not None:
                data_dict['voxel_num_points'] = voxel_num_points[keep_mask]
            
            # ❌ 删除了这部分错误代码:
            # if lidar_valid is not None:
            #     data_dict['lidar_valid'] = lidar_valid[keep_mask]  # 这里出错!
            
            # ✅ lidar_valid保持不变,在后续阶段直接使用
            
            if not config.get('SILENT', True):
                print(f"[Denoiser] Final kept: {keep_mask.sum()}/{len(keep_mask)} ({keep_mask.mean()*100:.1f}%)")
        
        return data_dict
    
    def _statistical_outlier_removal(self, voxel_coords, neighbors=20, std_ratio=2.0):
        """SOR: 统计离群点移除"""
        from scipy.spatial import cKDTree
        
        coords_xyz = voxel_coords[:, 1:].astype(np.float32)
        tree = cKDTree(coords_xyz)
        
        k = min(neighbors + 1, len(coords_xyz))
        distances, _ = tree.query(coords_xyz, k=k)
        mean_distances = distances[:, 1:].mean(axis=1)
        
        global_mean = mean_distances.mean()
        global_std = mean_distances.std()
        
        threshold = global_mean + std_ratio * global_std
        keep_mask = mean_distances < threshold
        
        return keep_mask
    
    def _radius_outlier_removal(self, voxel_coords, min_neighbors=2, search_radius=1):
        """ROR: 半径离群点移除"""
        from scipy.spatial import cKDTree
        
        coords_xyz = voxel_coords[:, 1:].astype(np.float32)
        tree = cKDTree(coords_xyz)
        
        neighbor_counts = np.array([
            len(tree.query_ball_point(coord, r=search_radius)) - 1
            for coord in coords_xyz
        ])
        
        keep_mask = neighbor_counts >= min_neighbors
        
        return keep_mask

    def forward(self, data_dict):
        """数据处理主流程"""
        for cur_processor in self.data_processor_queue:
            data_dict = cur_processor(data_dict=data_dict)

        return data_dict