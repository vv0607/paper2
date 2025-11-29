# generate_depth_with_attention.py - 修正版
import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import cv2

# 添加CBAM模块路径
import sys
sys.path.append('/home/dell/data/xzh/fang/MPCF/MPCF--3d_object_detection-main')
from pcdet.models.model_utils.cbam import CBAM

def enhance_depth_with_attention():
    """
    使用CBAM注意力增强现有深度图
    """
    
    # 路径设置
    base_path = '/home/dell/data/xzh/fang/MPCF/MPCF--3d_object_detection-main/data/kitti_pseudo'
    image_dir = os.path.join(base_path, 'training/image_2')
    input_depth_dir = os.path.join(base_path, 'training/depth_dense_twise')
    output_depth_dir = os.path.join(base_path, 'training/depth_dense_cbam')
    
    # 创建输出目录
    os.makedirs(output_depth_dir, exist_ok=True)
    
    # 初始化CBAM
    cbam = CBAM(in_planes=3, ratio=3, kernel_size=7)
    cbam.eval()
    
    # 获取深度图文件列表
    depth_files = [f for f in os.listdir(input_depth_dir) if f.endswith('.png')]
    print(f"找到 {len(depth_files)} 个深度图文件")
    
    processed_count = 0
    
    for depth_file in depth_files:
        idx = depth_file.replace('.png', '')
        
        try:
            # 1. 读取RGB图像
            img_path = os.path.join(image_dir, f'{idx}.png')
            if not os.path.exists(img_path):
                print(f"图像不存在，跳过: {img_path}")
                continue
                
            image = Image.open(img_path).convert('RGB')
            image_np = np.array(image)
            h, w = image_np.shape[:2]
            
            # 转换为tensor
            image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            
            # 2. 通过CBAM获取注意力图
            with torch.no_grad():
                # 获取注意力加权后的图像
                attended_image = cbam(image_tensor)
                
                # 计算注意力权重
                attention_weights = torch.mean(attended_image, dim=1, keepdim=True)
                attention_weights = attention_weights.squeeze().numpy()
                
                # 归一化到[0.8, 1.2]范围（避免过度调整深度）
                if attention_weights.max() > attention_weights.min():
                    attention_weights = 0.8 + 0.4 * (attention_weights - attention_weights.min()) / (attention_weights.max() - attention_weights.min())
                else:
                    attention_weights = np.ones_like(attention_weights)
            
            # 3. 读取原始深度图
            depth_path = os.path.join(input_depth_dir, depth_file)
            depth_img = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
            
            if depth_img is None:
                print(f"无法读取深度图: {depth_path}")
                continue
                
            # 4. 应用注意力权重
            depth_float = depth_img.astype(np.float32)
            
            # 调整权重大小以匹配深度图
            if attention_weights.shape != depth_float.shape:
                attention_weights = cv2.resize(attention_weights, (depth_float.shape[1], depth_float.shape[0]))
            
            # 应用权重
            enhanced_depth = depth_float * attention_weights
            
            # 转回uint16
            enhanced_depth = np.clip(enhanced_depth, 0, 65535).astype(np.uint16)
            
            # 5. 保存增强后的深度图
            output_path = os.path.join(output_depth_dir, depth_file)
            cv2.imwrite(output_path, enhanced_depth)
            
            processed_count += 1
            if processed_count % 500 == 0:
                print(f'已处理 {processed_count}/{len(depth_files)} 个文件')
                
        except Exception as e:
            print(f"处理 {idx} 时出错: {e}")
            continue
    
    print(f"\n完成！共处理 {processed_count} 个深度图")
    print(f"增强的深度图保存到: {output_depth_dir}")

def verify_results():
    """验证生成的文件"""
    base_path = '/home/dell/data/xzh/fang/MPCF/MPCF--3d_object_detection-main/data/kitti_pseudo/training'
    
    dirs = {
        '原始深度图': 'depth_dense_twise',
        'CBAM深度图': 'depth_dense_cbam',
        '原始伪点云': 'depth_pseudo_rgbseguv_twise',
        'CBAM伪点云': 'depth_pseudo_cbam'
    }
    
    print("\n=== 文件统计 ===")
    for name, dir_name in dirs.items():
        dir_path = os.path.join(base_path, dir_name)
        if os.path.exists(dir_path):
            files = os.listdir(dir_path)
            print(f"{name}: {len(files)} 个文件")
        else:
            print(f"{name}: 目录不存在")

if __name__ == '__main__':
    enhance_depth_with_attention()
    verify_results()