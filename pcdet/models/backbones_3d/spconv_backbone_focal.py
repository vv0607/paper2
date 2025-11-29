from functools import partial
import torch
import spconv.pytorch as spconv
import torch.nn as nn

from .focal_sparse_conv.focal_sparse_conv import FocalSparseConv
from .SemanticSeg.pyramid_ffn import PyramidFeat2D


class objDict:
    @staticmethod
    def to_object(obj: object, **data):
        obj.__dict__.update(data)

class ConfigDict:
    def __init__(self, name):
        self.name = name
    def __getitem__(self, item):
        return getattr(self, item)


class SparseSequentialBatchdict(spconv.SparseSequential):
    def __init__(self, *args, **kwargs):
        super(SparseSequentialBatchdict, self).__init__(*args, **kwargs)

    def forward(self, input, batch_dict=None):
        for k, module in self._modules.items():
            if module is None:
                continue
            if isinstance(module, (FocalSparseConv,)):
                input, batch_dict = module(input, batch_dict)
            else:
                input = module(input)
        return input, batch_dict


def post_act_block(in_channels, out_channels, kernel_size, indice_key=None, stride=1, padding=0,
                   conv_type='subm', norm_fn=None):

    if conv_type == 'subm':
        conv = spconv.SubMConv3d(in_channels, out_channels, kernel_size, bias=False, indice_key=indice_key)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                   bias=False, indice_key=indice_key)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv3d(in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False)
    else:
        raise NotImplementedError

    m = spconv.SparseSequential(
        conv,
        norm_fn(out_channels),
        nn.ReLU(True),
    )

    return m


class SparseBasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, norm_fn=None, downsample=None, indice_key=None):
        super(SparseBasicBlock, self).__init__()

        assert norm_fn is not None
        bias = norm_fn is not None
        self.conv1 = spconv.SubMConv3d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU(True)
        self.conv2 = spconv.SubMConv3d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = out.replace_feature(self.bn1(out.features))
        out = out.replace_feature(self.relu(out.features))

        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out.replace_feature(out.features + identity.features)
        out = out.replace_feature(self.relu(out.features))

        return out


class VoxelBackBone8xFocal(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg

        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        
        # ✅ 强制使用YAML配置的维度,忽略传入的input_channels
        yaml_input_channels = model_cfg.get('INPUT_CHANNELS', input_channels)
        print(f"[DEBUG] Backbone input_channels from args: {input_channels}")
        print(f"[DEBUG] Backbone input_channels from YAML: {yaml_input_channels}")
        print(f"[DEBUG] Using: {yaml_input_channels}")
        
        self.sparse_shape = grid_size[::-1] + [1, 0, 0]

        # ✅ 使用YAML配置的维度创建第一层卷积
        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(yaml_input_channels, 16, 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(16),
            nn.ReLU(True),
        )

        block = post_act_block

        use_img = model_cfg.get('USE_IMG', False)
        topk = model_cfg.get('TOPK', True)
        threshold = model_cfg.get('THRESHOLD', 0.5)
        kernel_size = model_cfg.get('KERNEL_SIZE', 3)
        mask_multi = model_cfg.get('MASK_MULTI', False)
        skip_mask_kernel = model_cfg.get('SKIP_MASK_KERNEL', False)
        skip_mask_kernel_image =  model_cfg.get('SKIP_MASK_KERNEL_IMG', False)
        enlarge_voxel_channels = model_cfg.get('ENLARGE_VOXEL_CHANNELS', -1)
        img_pretrain = model_cfg.get('IMG_PRETRAIN', "checkpoints/deeplabv3_resnet50_coco-cd0a2569.pth")
        use_stages = model_cfg.get('USE_STAGES', [1, 2, 3])
        
        if use_img:
            # 🔥 先只用layer1测试
            model_cfg_seg = dict(
                name='SemDeepLabV3',
                backbone='ResNet50',
                num_class=21,
                args={
                    "feat_extract_layer": ["layer1"],  # ← 只用1层
                    "pretrained_path": img_pretrain
                },
                channel_reduce={
                    "in_channels": [256],
                    "out_channels": [64],  # ← 64通道
                    "kernel_size": [1],
                    "stride": [1],
                    "bias": [False]
                }
            )
            
            cfg_dict = ConfigDict('SemDeepLabV3')
            objDict.to_object(cfg_dict, **model_cfg_seg)
            self.semseg = PyramidFeat2D(optimize=True, model_cfg=cfg_dict)
            
            # 只创建layer1的融合模块
            self.conv_focal_multimodal_layer1 = FocalSparseConv(
                16, 16,
                image_channel=64,  # ← 64通道
                topk=topk,
                threshold=threshold,
                use_img=True,
                skip_mask_kernel=skip_mask_kernel_image,
                voxel_stride=1,
                norm_fn=norm_fn,
                indice_key='spconv_focal_multimodal_layer1'
            )

        special_spconv_fn = partial(FocalSparseConv, mask_multi=mask_multi, enlarge_voxel_channels=enlarge_voxel_channels,
                                    topk=topk, threshold=threshold, kernel_size=kernel_size, padding=kernel_size//2,
                                    skip_mask_kernel=skip_mask_kernel)
        self.use_img = use_img

        self.conv1 = SparseSequentialBatchdict(
            block(16, 16, 3, norm_fn=norm_fn, padding=1, indice_key='subm1'),
            special_spconv_fn(16, 16, voxel_stride=1, norm_fn=norm_fn, indice_key='focal1') if 1 in use_stages else None,
        )

        self.conv2 =SparseSequentialBatchdict(
            # [1600, 1408, 41] <- [800, 704, 21]
            block(16, 32, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv2', conv_type='spconv'),
            block(32, 32, 3, norm_fn=norm_fn, padding=1, indice_key='subm2'),
            block(32, 32, 3, norm_fn=norm_fn, padding=1, indice_key='subm2'),
            special_spconv_fn(32, 32, voxel_stride=2, norm_fn=norm_fn, indice_key='focal2') if 2 in use_stages else None,
        )

        self.conv3 = SparseSequentialBatchdict(
            # [800, 704, 21] <- [400, 352, 11]
            block(32, 64, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv3', conv_type='spconv'),
            block(64, 64, 3, norm_fn=norm_fn, padding=1, indice_key='subm3'),
            block(64, 64, 3, norm_fn=norm_fn, padding=1, indice_key='subm3'),
            special_spconv_fn(64, 64, voxel_stride=4, norm_fn=norm_fn, indice_key='focal3') if 3 in use_stages else None,
        )

        self.conv4 = SparseSequentialBatchdict(
            # [400, 352, 11] <- [200, 176, 5]
            block(64, 64, 3, norm_fn=norm_fn, stride=2, padding=(0, 1, 1), indice_key='spconv4', conv_type='spconv'),
            block(64, 64, 3, norm_fn=norm_fn, padding=1, indice_key='subm4'),
            block(64, 64, 3, norm_fn=norm_fn, padding=1, indice_key='subm4'),
        )

        last_pad = 0
        last_pad = self.model_cfg.get('last_pad', last_pad)
        self.conv_out = spconv.SparseSequential(
            # [200, 150, 5] -> [200, 150, 2]
            spconv.SparseConv3d(64, 128, (3, 1, 1), stride=(2, 1, 1), padding=last_pad,
                                bias=False, indice_key='spconv_down2'),
            norm_fn(128),
            nn.ReLU(True),
        )
        self.num_point_features = 128
        self.backbone_channels = {
            'x_conv1': 16,
            'x_conv2': 32,
            'x_conv3': 64,
            'x_conv4': 64
        }
        
    def forward(self, batch_dict):
        voxel_features = batch_dict['voxel_features']
        voxel_coords = batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']
        
        print(f"[DEBUG Backbone] voxel_features shape: {voxel_features.shape}")
        print(f"[DEBUG Backbone] voxel_coords shape: {voxel_coords.shape}")
        
        # 确保坐标是整数类型
        if not isinstance(voxel_coords, torch.Tensor):
            voxel_coords = torch.from_numpy(voxel_coords)
        voxel_coords = voxel_coords.int().contiguous()
        
        assert voxel_coords.ndim == 2, f"coords must be 2D, got {voxel_coords.shape}"
        assert voxel_coords.shape[1] == 4, f"coords must be (N, 4), got {voxel_coords.shape}"
        
        # ✅ 删除维度检查和padding,直接创建稀疏张量
        input_sp_tensor = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords,
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )
        
        batch_dict['loss_box_of_pts'] = 0

        x = self.conv_input(input_sp_tensor)
        x_conv1, batch_dict = self.conv1(x, batch_dict)

        # 🔥 提取多尺度图像特征
        if self.use_img:
            if 'calib' not in batch_dict or 'images' not in batch_dict:
                print(f"[WARNING] Missing calib or images")
            else:
                image_features = self.semseg(batch_dict['images'])
                x_image = image_features['layer1_feat2d']
                
                print(f"[DEBUG] x_image shape: {x_image.shape}")
                print(f"[DEBUG] x_conv1 features shape: {x_conv1.features.shape}")
                
                x_conv1, batch_dict = self.conv_focal_multimodal_layer1(
                    x_conv1, batch_dict, x_image
                )

        x_conv2, batch_dict = self.conv2(x_conv1, batch_dict)
        x_conv3, batch_dict = self.conv3(x_conv2, batch_dict)
        x_conv4, batch_dict = self.conv4(x_conv3, batch_dict)

        out = self.conv_out(x_conv4)

        batch_dict.update({
            'encoded_spconv_tensor': out,
            'encoded_spconv_tensor_stride': 8
        })
        batch_dict.update({
            'multi_scale_3d_features': {
                'x_conv1': x_conv1,
                'x_conv2': x_conv2,
                'x_conv3': x_conv3,
                'x_conv4': x_conv4,
            }
        })
        batch_dict.update({
            'multi_scale_3d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
            }
        })
        
        # 转换为 BEV 特征
        spatial_features = out.dense()
        N, C, D, H, W = spatial_features.shape
        
        if D > 1:
            spatial_features = spatial_features.mean(dim=2)
        else:
            spatial_features = spatial_features.squeeze(2)
        
        batch_dict['spatial_features'] = spatial_features

        return batch_dict