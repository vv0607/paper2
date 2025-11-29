import sys
from pathlib import Path

# 添加项目根目录到路径
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import yaml
from easydict import EasyDict
from pcdet.datasets.kitti.kitti_dataset import KittiDataset

def main():
    # 加载配置
    config_path = ROOT_DIR / 'tools/cfgs/dataset_configs/kitti_dataset_custom.yaml'
    print(f"Loading config from: {config_path}")
    
    with open(config_path, 'r') as f:
        dataset_cfg = EasyDict(yaml.safe_load(f))
    
    # 数据路径
    data_path = ROOT_DIR / 'data/kitti_pseudo'
    save_path = data_path
    
    print(f"Data path: {data_path}")
    print(f"Save path: {save_path}")
    
    # 创建数据集信息和GT数据库
    print('=' * 60)
    print('Starting KITTI database generation...')
    print('=' * 60)
    
    KittiDataset.create_kitti_infos(
        dataset_cfg=dataset_cfg,
        class_names=['Car', 'Pedestrian', 'Cyclist'],
        data_path=data_path,
        save_path=save_path,
        workers=4
    )
    
    print('=' * 60)
    print('Database generation completed!')
    print('=' * 60)

if __name__ == '__main__':
    main()