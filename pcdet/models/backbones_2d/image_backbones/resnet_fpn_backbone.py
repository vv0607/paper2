"""
ResNet50 + FPN 图像Backbone实现
替代原有的简单CNN，提供更强的多尺度特征提取能力

使用方法:
1. 下载ResNet50预训练权重到 pretrained/resnet50-19c8e357.pth
2. 在配置中设置 IMAGE_BACKBONE.NAME = 'ResNetFPN'
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict


# ==================== ResNet基础模块 ====================

class BasicBlock(nn.Module):
    """ResNet基础块"""
    expansion = 1
    
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity
        out = self.relu(out)
        
        return out


class Bottleneck(nn.Module):
    """ResNet瓶颈块 (用于ResNet50/101/152)"""
    expansion = 4
    
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity
        out = self.relu(out)
        
        return out


# ==================== ResNet主干网络 ====================

class ResNet(nn.Module):
    """ResNet backbone (ResNet50)"""
    
    def __init__(self, depth=50, pretrained=True, frozen_stages=1, norm_eval=True):
        super().__init__()
        
        self.depth = depth
        self.frozen_stages = frozen_stages
        self.norm_eval = norm_eval
        
        # 根据depth选择block和layers
        if depth == 50:
            block = Bottleneck
            layers = [3, 4, 6, 3]
        elif depth == 101:
            block = Bottleneck
            layers = [3, 4, 23, 3]
        else:
            raise ValueError(f"Unsupported ResNet depth: {depth}")
        
        self.inplanes = 64
        
        # Stem层
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # 4个stage
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        # 初始化权重
        self._init_weights()
        
        # 加载预训练权重
        if pretrained:
            self._load_pretrained_weights()
            
        # 冻结部分层
        self._freeze_stages()
    
    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _load_pretrained_weights(self):
        """加载ImageNet预训练权重"""
        try:
            import torchvision
            pretrained_dict = torchvision.models.resnet50(pretrained=True).state_dict()
            model_dict = self.state_dict()
            
            # 过滤掉不匹配的键
            pretrained_dict = {k: v for k, v in pretrained_dict.items() 
                             if k in model_dict and v.shape == model_dict[k].shape}
            
            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict)
            
            print(f"✅ Loaded ImageNet pretrained weights for ResNet{self.depth}")
            print(f"   Loaded {len(pretrained_dict)}/{len(model_dict)} layers")
        except Exception as e:
            print(f"⚠️ Failed to load pretrained weights: {e}")
            print("   Training from scratch...")
    
    def _freeze_stages(self):
        """冻结前几个stage"""
        if self.frozen_stages >= 0:
            self.bn1.eval()
            for m in [self.conv1, self.bn1]:
                for param in m.parameters():
                    param.requires_grad = False
        
        for i in range(1, self.frozen_stages + 1):
            layer = getattr(self, f'layer{i}')
            layer.eval()
            for param in layer.parameters():
                param.requires_grad = False
    
    def train(self, mode=True):
        super().train(mode)
        self._freeze_stages()
        
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
    
    def forward(self, x):
        """
        返回多尺度特征
        Returns:
            outs: [C2, C3, C4, C5] 4个不同分辨率的特征
        """
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # 4个stage
        c2 = self.layer1(x)   # 1/4分辨率
        c3 = self.layer2(c2)  # 1/8分辨率
        c4 = self.layer3(c3)  # 1/16分辨率
        c5 = self.layer4(c4)  # 1/32分辨率
        
        return [c2, c3, c4, c5]


# ==================== FPN (Feature Pyramid Network) ====================

class FPN(nn.Module):
    """Feature Pyramid Network"""
    
    def __init__(self, 
                 in_channels=[256, 512, 1024, 2048],  # ResNet50的C2-C5通道数
                 out_channels=256,
                 num_outs=4,
                 start_level=0,
                 add_extra_convs=False):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.start_level = start_level
        
        # Lateral卷积 (1x1)
        self.lateral_convs = nn.ModuleList()
        for i in range(self.num_ins):
            l_conv = nn.Conv2d(in_channels[i], out_channels, 1)
            self.lateral_convs.append(l_conv)
        
        # FPN卷积 (3x3)
        self.fpn_convs = nn.ModuleList()
        for i in range(self.num_outs):
            fpn_conv = nn.Conv2d(out_channels, out_channels, 3, padding=1)
            self.fpn_convs.append(fpn_conv)
        
        # 额外的下采样层
        self.add_extra_convs = add_extra_convs
        if add_extra_convs:
            self.extra_convs = nn.ModuleList()
            for i in range(num_outs - self.num_ins):
                extra_conv = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)
                self.extra_convs.append(extra_conv)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, inputs):
        """
        Args:
            inputs: [C2, C3, C4, C5] from ResNet
        Returns:
            outs: [P2, P3, P4, P5] 或更多层
        """
        assert len(inputs) == len(self.in_channels)
        
        # 1. 通过lateral卷积转换到统一通道数
        laterals = [
            lateral_conv(inputs[i])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]
        
        # 2. 自顶向下路径 + 横向连接
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            # 上采样高层特征
            upsampled = F.interpolate(
                laterals[i], 
                size=laterals[i-1].shape[2:],
                mode='nearest'
            )
            # 与低层特征相加
            laterals[i-1] = laterals[i-1] + upsampled
        
        # 3. 通过3x3卷积生成最终特征
        outs = [
            self.fpn_convs[i](laterals[i])
            for i in range(used_backbone_levels)
        ]
        
        # 4. 添加额外的下采样层（如果需要）
        if self.add_extra_convs and self.num_outs > len(outs):
            for i in range(self.num_outs - len(outs)):
                if i == 0:
                    outs.append(self.extra_convs[i](outs[-1]))
                else:
                    outs.append(self.extra_convs[i](F.relu(outs[-1])))
        
        return outs


# ==================== CBAM注意力模块 ====================

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(x_cat)
        return self.sigmoid(out)


class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(in_channels, reduction)
        self.sa = SpatialAttention()
    
    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# ==================== 完整的ResNet-FPN Backbone ====================

class ResNetFPN(nn.Module):
    """
    完整的ResNet50 + FPN图像backbone
    
    配置示例:
        IMAGE_BACKBONE:
            NAME: ResNetFPN
            RESNET:
                DEPTH: 50
                PRETRAINED: True
                FROZEN_STAGES: 1
                NORM_EVAL: True
            FPN:
                IN_CHANNELS: [256, 512, 1024, 2048]
                OUT_CHANNELS: 256
                NUM_OUTS: 4
            USE_ATTENTION: True
            ATTENTION_TYPE: 'CBAM'
    """
    
    def __init__(self, model_cfg):
        super().__init__()
        
        # ResNet配置
        resnet_cfg = model_cfg.get('RESNET', {})
        depth = resnet_cfg.get('DEPTH', 50)
        pretrained = resnet_cfg.get('PRETRAINED', True)
        frozen_stages = resnet_cfg.get('FROZEN_STAGES', 1)
        norm_eval = resnet_cfg.get('NORM_EVAL', True)
        
        # FPN配置
        fpn_cfg = model_cfg.get('FPN', {})
        in_channels = fpn_cfg.get('IN_CHANNELS', [256, 512, 1024, 2048])
        out_channels = fpn_cfg.get('OUT_CHANNELS', 256)
        num_outs = fpn_cfg.get('NUM_OUTS', 4)
        
        # 注意力配置
        use_attention = model_cfg.get('USE_ATTENTION', True)
        attention_type = model_cfg.get('ATTENTION_TYPE', 'CBAM')
        
        # 构建网络
        self.resnet = ResNet(
            depth=depth,
            pretrained=pretrained,
            frozen_stages=frozen_stages,
            norm_eval=norm_eval
        )
        
        self.fpn = FPN(
            in_channels=in_channels,
            out_channels=out_channels,
            num_outs=num_outs
        )
        
        # 注意力模块
        self.use_attention = use_attention
        if use_attention:
            if attention_type == 'CBAM':
                self.attention = nn.ModuleList([
                    CBAM(out_channels) for _ in range(num_outs)
                ])
            else:
                raise ValueError(f"Unsupported attention type: {attention_type}")
        
        self.out_channels = out_channels
        self.num_outs = num_outs
        
        print(f"✅ Initialized ResNet{depth}-FPN with {num_outs} outputs")
        print(f"   Output channels: {out_channels}")
        print(f"   Attention: {attention_type if use_attention else 'None'}")
    
    def forward(self, x):
        """
        Args:
            x: 输入图像 [B, 3, H, W]
        Returns:
            fpn_features: 多尺度特征列表 [P2, P3, P4, P5]
                         每个特征: [B, 256, H_i, W_i]
        """
        # 1. ResNet提取多尺度特征
        resnet_features = self.resnet(x)  # [C2, C3, C4, C5]
        
        # 2. FPN融合
        fpn_features = self.fpn(resnet_features)  # [P2, P3, P4, P5]
        
        # 3. 应用注意力
        if self.use_attention:
            fpn_features = [
                self.attention[i](feat) 
                for i, feat in enumerate(fpn_features)
            ]
        
        return fpn_features
    
    def get_output_feature_dim(self):
        """返回输出特征维度"""
        return self.out_channels


# ==================== 用于替换原fusion模块的适配器 ====================

class ImageBackboneAdapter(nn.Module):
    """
    适配器: 将ResNet-FPN的多尺度输出转换为单一特征
    用于无缝替换原有的简单CNN backbone
    """
    
    def __init__(self, model_cfg):
        super().__init__()
        
        self.backbone = ResNetFPN(model_cfg)
        out_channels = self.backbone.out_channels
        
        # 特征融合: 将多尺度特征融合成单一特征
        # 策略: 使用P4 (1/16分辨率) 作为主特征
        self.feature_selector = 2  # 选择P4 (index=2对应1/16)
        
        # 可选: 多尺度融合
        self.use_multi_scale = model_cfg.get('USE_MULTI_SCALE_FUSION', False)
        if self.use_multi_scale:
            # 将P3, P4, P5融合
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(out_channels * 3, out_channels, 1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
    
    def forward(self, x):
        """
        Args:
            x: [B, 3, H, W]
        Returns:
            feat: [B, 256, H/16, W/16] 单一特征图
        """
        # 获取多尺度特征
        fpn_features = self.backbone(x)
        
        if not self.use_multi_scale:
            # 直接使用P4
            return fpn_features[self.feature_selector]
        else:
            # 多尺度融合
            p3, p4, p5 = fpn_features[1:4]
            
            # 上采样到统一尺寸
            p5_up = F.interpolate(p5, size=p4.shape[2:], mode='bilinear', align_corners=False)
            p3_down = F.max_pool2d(p3, kernel_size=2, stride=2)
            
            # 拼接并融合
            feat = torch.cat([p3_down, p4, p5_up], dim=1)
            feat = self.fusion_conv(feat)
            
            return feat
    
    def get_output_feature_dim(self):
        return self.backbone.out_channels


# ==================== 注册到模型工厂 ====================

def build_image_backbone(model_cfg):
    """
    构建图像backbone
    
    在配置中指定:
        MODEL:
            IMAGE_BACKBONE:
                NAME: ResNetFPN
    """
    backbone_name = model_cfg.get('NAME', 'ResNetFPN')
    
    if backbone_name == 'ResNetFPN':
        return ImageBackboneAdapter(model_cfg)
    else:
        raise NotImplementedError(f"Image backbone {backbone_name} not implemented")


if __name__ == '__main__':
    # 测试代码
    print("=" * 50)
    print("Testing ResNet50-FPN Image Backbone")
    print("=" * 50)
    
    # 创建配置
    model_cfg = {
        'NAME': 'ResNetFPN',
        'RESNET': {
            'DEPTH': 50,
            'PRETRAINED': False,  # 测试时不加载预训练
            'FROZEN_STAGES': 1,
            'NORM_EVAL': True
        },
        'FPN': {
            'IN_CHANNELS': [256, 512, 1024, 2048],
            'OUT_CHANNELS': 256,
            'NUM_OUTS': 4
        },
        'USE_ATTENTION': True,
        'ATTENTION_TYPE': 'CBAM',
        'USE_MULTI_SCALE_FUSION': True
    }
    
    # 创建模型
    model = build_image_backbone(model_cfg)
    model.eval()
    
    # 测试输入
    x = torch.randn(2, 3, 384, 1280)  # KITTI图像尺寸
    
    print(f"\nInput shape: {x.shape}")
    
    # 前向传播
    with torch.no_grad():
        output = model(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Output channels: {model.get_output_feature_dim()}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {total_params - trainable_params:,}")
    
    print("\n" + "=" * 50)
    print("✅ Test passed!")
    print("=" * 50)