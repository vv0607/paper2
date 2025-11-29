#!/usr/bin/env python
"""
简化版诊断脚本：直接从dataset读取数据，避免dataloader的复杂性

使用方法：
    cd tools
    python diagnose_zero_ap_simple.py --cfg_file cfgs/kitti_models/voxel_rcnn_fusion_focals_13d.yaml
"""

import torch
import numpy as np
import argparse
from pathlib import Path
from collections import defaultdict

import sys
sys.path.append('..')

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.utils import common_utils

def points_in_boxes_cpu(points, boxes):
    """
    简单检查点是否在box内（仅BEV，忽略旋转）
    Args:
        points: (N, 3) [x, y, z]
        boxes: (M, 7) [x, y, z, dx, dy, dz, heading]
    Returns:
        mask: (M, N) bool
    """
    if not isinstance(points, torch.Tensor):
        points = torch.from_numpy(points).float()
    if not isinstance(boxes, torch.Tensor):
        boxes = torch.from_numpy(boxes).float()
    
    assert boxes.shape[1] >= 7
    assert points.shape[1] >= 3
    
    mask = torch.zeros(boxes.shape[0], points.shape[0], dtype=torch.bool)
    
    for i, box in enumerate(boxes):
        x, y, z, dx, dy, dz = box[:6]
        
        # 简化：只检查2D BEV范围（忽略旋转）
        x_min, x_max = x - dx/2, x + dx/2
        y_min, y_max = y - dy/2, y + dy/2
        z_min, z_max = z - dz/2, z + dz/2
        
        mask[i] = (
            (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] <= y_max) &
            (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
        )
    
    return mask

def diagnose_dataset(cfg):
    """诊断数据集中的小目标情况"""
    
    print("\n" + "="*80)
    print("🔍 开始诊断数据集（简化版）...")
    print("="*80)
    
    # 直接构建dataset（不用dataloader）
    print("\n📦 正在加载数据集...")
    
    from pcdet.datasets import build_dataloader
    train_set, _, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=0,  # 不使用多进程
        training=True,
        logger=common_utils.create_logger()
    )
    
    print(f"✅ 数据集加载成功！")
    print(f"   - 训练集大小: {len(train_set)}")
    print(f"   - 类别: {cfg.CLASS_NAMES}")
    
    # 统计信息
    stats = {
        'Car': {
            'total_boxes': 0, 
            'total_points': 0, 
            'zero_point_boxes': 0,
            'points_per_box': []
        },
        'Pedestrian': {
            'total_boxes': 0, 
            'total_points': 0, 
            'zero_point_boxes': 0,
            'points_per_box': []
        },
        'Cyclist': {
            'total_boxes': 0, 
            'total_points': 0, 
            'zero_point_boxes': 0,
            'points_per_box': []
        }
    }
    
    # 采样检查
    num_samples = min(100, len(train_set))
    print(f"\n🔍 检查前 {num_samples} 个样本...")
    print("-" * 80)
    
    for i in range(num_samples):
        # 🔥 直接从dataset获取单个样本
        try:
            data_dict = train_set[i]
        except Exception as e:
            print(f"⚠️  Sample {i}: 加载失败: {e}")
            continue
        
        # 提取数据
        if 'points' not in data_dict:
            print(f"⚠️  Sample {i}: 没有points字段")
            continue
        
        points = data_dict['points']
        
        # 确保points是numpy或tensor
        if not isinstance(points, (np.ndarray, torch.Tensor)):
            print(f"⚠️  Sample {i}: points类型错误: {type(points)}")
            continue
        
        if isinstance(points, torch.Tensor):
            points = points.numpy()
        
        # 检查维度
        if points.ndim != 2:
            print(f"⚠️  Sample {i}: points维度错误: {points.shape}")
            continue
        
        # 提取GT boxes和names
        gt_boxes = data_dict.get('gt_boxes', None)
        gt_names = data_dict.get('gt_names', None)
        
        if gt_boxes is None or gt_names is None:
            continue
        
        if isinstance(gt_boxes, torch.Tensor):
            gt_boxes = gt_boxes.numpy()
        
        # 过滤无效的GT
        if gt_boxes.shape[1] == 8:
            # 有cls_id
            valid_mask = gt_boxes[:, 7] > 0
            gt_boxes = gt_boxes[valid_mask]
            gt_names = [gt_names[j] for j in range(len(gt_names)) if valid_mask[j]]
        
        if i % 20 == 0:
            print(f"\n📄 Sample {i}:")
            print(f"   总点数: {len(points)}")
            print(f"   点云维度: {points.shape[1]}D")
            print(f"   GT数量: {len(gt_boxes)}")
            if len(gt_names) > 0:
                print(f"   GT类别: {list(gt_names)[:5]}")  # 只显示前5个
        
        # 分析每个GT box
        for j, (box, name) in enumerate(zip(gt_boxes, gt_names)):
            if name not in stats:
                continue
            
            # 计算box内的点数
            try:
                points_xyz = points[:, :3]
                box_7d = box[:7]
                mask = points_in_boxes_cpu(points_xyz, box_7d.reshape(1, -1))
                num_points = mask[0].sum().item()
            except Exception as e:
                print(f"⚠️  Sample {i}, GT {j} ({name}): 计算点数失败: {e}")
                num_points = 0
            
            # 更新统计
            stats[name]['total_boxes'] += 1
            stats[name]['total_points'] += num_points
            stats[name]['points_per_box'].append(num_points)
            
            if num_points == 0:
                stats[name]['zero_point_boxes'] += 1
            
            if i % 20 == 0 and j < 5:  # 只显示前5个GT
                print(f"   - [{name}] GT{j}: {num_points} points")
    
    # 打印统计结果
    print("\n" + "="*80)
    print("📊 诊断结果:")
    print("="*80)
    
    all_ok = True
    
    for cls_name in ['Car', 'Pedestrian', 'Cyclist']:
        cls_stats = stats[cls_name]
        total_boxes = cls_stats['total_boxes']
        
        print(f"\n🏷️  {cls_name}:")
        print("-" * 40)
        
        if total_boxes == 0:
            print(f"   ❌ 没有找到任何{cls_name}样本！")
            print(f"   💡 可能原因：")
            print(f"      - 数据集配置错误")
            print(f"      - CLASS_NAMES配置不匹配")
            print(f"      - 数据增强时被过滤")
            all_ok = False
            continue
        
        avg_points = cls_stats['total_points'] / total_boxes
        zero_ratio = cls_stats['zero_point_boxes'] / total_boxes * 100
        
        print(f"   ✅ GT Box数量: {total_boxes}")
        print(f"   📍 平均点数: {avg_points:.1f} points/box")
        
        # 点数分布
        points_array = np.array(cls_stats['points_per_box'])
        if len(points_array) > 0:
            print(f"   📊 点数分布:")
            print(f"      - 最小: {points_array.min()}")
            print(f"      - 最大: {points_array.max()}")
            print(f"      - 中位数: {np.median(points_array):.1f}")
            print(f"      - 25%分位: {np.percentile(points_array, 25):.1f}")
            print(f"      - 75%分位: {np.percentile(points_array, 75):.1f}")
        
        print(f"   🚫 零点Box: {cls_stats['zero_point_boxes']} ({zero_ratio:.1f}%)")
        
        # 问题诊断
        problems = []
        if avg_points < 5:
            problems.append(f"平均点数太少（{avg_points:.1f} < 5）")
        if zero_ratio > 30:
            problems.append(f"零点Box比例过高（{zero_ratio:.1f}% > 30%）")
        
        if problems:
            print(f"\n   ⚠️  发现问题:")
            for problem in problems:
                print(f"      - {problem}")
            all_ok = False
            
            # 建议
            print(f"\n   💡 建议:")
            if avg_points < 5:
                print(f"      1. 增加KNN配对半径（当前可能过小）")
                print(f"      2. 检查点云是否被FOV过滤过多")
                print(f"      3. 考虑使用更大的点云范围")
            if zero_ratio > 30:
                print(f"      4. 修改数据增强，降低过滤阈值")
                print(f"      5. 在生成13D点云时特殊处理小目标")
        else:
            print(f"   ✅ 数据状态正常")
    
    print("\n" + "="*80)
    if all_ok:
        print("✅ 数据集诊断通过！")
        print("\n💡 如果AP仍然为0，问题可能在：")
        print("   1. 模型配置（检测阈值、NMS设置）")
        print("   2. 损失函数权重（类别不平衡）")
        print("   3. CPFE采样策略（小目标被忽略）")
        print("   4. 训练不充分（需要更多epochs）")
    else:
        print("❌ 发现数据问题！请按照上述建议修复。")
    print("="*80)
    
    return stats

def main():
    parser = argparse.ArgumentParser(description='诊断Pedestrian和Cyclist AP为0的问题（简化版）')
    parser.add_argument('--cfg_file', type=str, required=True,
                      help='配置文件路径')
    args = parser.parse_args()
    
    # 加载配置
    cfg_from_yaml_file(args.cfg_file, cfg)
    
    # 诊断数据集
    data_stats = diagnose_dataset(cfg)
    
    # 生成诊断报告
    print("\n" + "="*80)
    print("📝 诊断完成")
    print("="*80)
    
    print("\n🔍 接下来的步骤:")
    print("   1. 如果数据集有问题，参考 'AP为0问题诊断与解决方案.md' 的方案2")
    print("   2. 如果数据正常，使用优化后的配置文件重新训练")
    print("   3. 监控训练日志中小目标的损失是否正常")
    print("\n📄 详细解决方案文档：")
    print("   /mnt/user-data/outputs/AP为0问题诊断与解决方案.md")

if __name__ == '__main__':
    main()