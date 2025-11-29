#!/bin/bash
# 快速诊断脚本 - 检查为什么Pedestrian和Cyclist AP为0
# 使用方法: bash quick_diagnose.sh

echo "=========================================="
echo "🔍 开始诊断 Pedestrian/Cyclist AP=0 问题"
echo "=========================================="

# 1. 检查训练日志中的CLASS_NAMES
echo ""
echo "📋 检查1: 训练时使用的CLASS_NAMES配置"
echo "=========================================="
if [ -d "output" ]; then
    log_file=$(find output -name "log_train*.txt" -type f | head -1)
    if [ -f "$log_file" ]; then
        echo "找到训练日志: $log_file"
        echo ""
        echo "训练时的CLASS_NAMES:"
        grep -A 3 "CLASS_NAMES" "$log_file" | head -10
        
        # 检查是否只有Car
        if grep -q "CLASS_NAMES.*\['Car'\]" "$log_file"; then
            echo ""
            echo "❌ 问题找到了！训练时只配置了Car类别"
            echo "   即使现在配置文件有3个类别，但checkpoint是用只有Car的配置训练的"
            echo ""
            echo "✅ 解决方案："
            echo "   1. 用当前的正确配置重新训练"
            echo "   2. python train.py --cfg_file your_config.yaml --batch_size 1 --epochs 80"
            exit 1
        elif grep -q "CLASS_NAMES.*Car.*Pedestrian.*Cyclist" "$log_file"; then
            echo ""
            echo "✅ CLASS_NAMES配置正确，包含3个类别"
        else
            echo ""
            echo "⚠️  无法确定CLASS_NAMES配置，请手动检查"
        fi
    else
        echo "⚠️  未找到训练日志文件"
    fi
else
    echo "⚠️  output目录不存在，可能还没有训练过"
fi

# 2. 检查训练进度（epoch数）
echo ""
echo "📋 检查2: 训练进度"
echo "=========================================="
if [ -d "output" ]; then
    ckpt_dir=$(find output -name "ckpt" -type d | head -1)
    if [ -d "$ckpt_dir" ]; then
        echo "Checkpoint目录: $ckpt_dir"
        echo ""
        echo "已训练的epoch:"
        ls "$ckpt_dir" | grep "checkpoint_epoch" | sort -V
        
        latest_epoch=$(ls "$ckpt_dir" | grep "checkpoint_epoch" | sort -V | tail -1 | sed 's/checkpoint_epoch_//' | sed 's/.pth//')
        
        if [ -n "$latest_epoch" ]; then
            echo ""
            echo "最新checkpoint: epoch $latest_epoch"
            
            if [ "$latest_epoch" -lt 40 ]; then
                echo "⚠️  训练epoch < 40，小目标可能还没收敛"
                echo "   建议: 继续训练到80 epoch"
            elif [ "$latest_epoch" -lt 60 ]; then
                echo "⚠️  训练epoch < 60，建议继续训练"
            else
                echo "✅ 训练epoch足够"
            fi
        fi
    else
        echo "⚠️  未找到checkpoint目录"
    fi
else
    echo "⚠️  output目录不存在"
fi

# 3. 检查训练数据分布
echo ""
echo "📋 检查3: 训练数据类别分布"
echo "=========================================="
if [ -f "data/kitti_pseudo/kitti_infos_train.pkl" ]; then
    python3 << 'EOF'
import pickle
from collections import Counter

try:
    with open('data/kitti_pseudo/kitti_infos_train.pkl', 'rb') as f:
        infos = pickle.load(f)
    
    all_names = []
    for info in infos:
        if 'annos' in info:
            all_names.extend(info['annos']['name'])
    
    counter = Counter(all_names)
    print("训练集类别分布:")
    for cls in ['Car', 'Pedestrian', 'Cyclist', 'Van', 'Person_sitting', 'Tram', 'Misc']:
        if cls in counter:
            count = counter[cls]
            print(f"  {cls:20s}: {count:6d} 个标注框")
    
    # 检查是否有足够的小目标
    print("")
    pedestrian_count = counter.get('Pedestrian', 0)
    cyclist_count = counter.get('Cyclist', 0)
    
    if pedestrian_count < 500:
        print(f"⚠️  Pedestrian 样本较少 ({pedestrian_count})")
        print("   建议: 增加数据增强中的采样数量")
    else:
        print(f"✅ Pedestrian 样本足够 ({pedestrian_count})")
    
    if cyclist_count < 500:
        print(f"⚠️  Cyclist 样本较少 ({cyclist_count})")
        print("   建议: 增加数据增强中的采样数量")
    else:
        print(f"✅ Cyclist 样本足够 ({cyclist_count})")
        
except Exception as e:
    print(f"❌ 读取训练数据失败: {e}")
EOF
else
    echo "⚠️  未找到训练数据info文件: data/kitti_pseudo/kitti_infos_train.pkl"
fi

# 4. 检查最近的训练loss
echo ""
echo "📋 检查4: 最近的训练loss"
echo "=========================================="
if [ -d "output" ]; then
    log_file=$(find output -name "log_train*.txt" -type f | head -1)
    if [ -f "$log_file" ]; then
        echo "最近100行的loss:"
        tail -100 "$log_file" | grep "loss" | tail -10
    fi
fi

# 总结
echo ""
echo "=========================================="
echo "📊 诊断总结"
echo "=========================================="
echo ""
echo "请根据上面的检查结果判断问题："
echo ""
echo "1️⃣  如果训练时CLASS_NAMES只有Car:"
echo "   → 必须重新训练，不能继续用旧checkpoint"
echo ""
echo "2️⃣  如果训练epoch < 60:"
echo "   → 继续训练到80 epoch"
echo ""
echo "3️⃣  如果Pedestrian/Cyclist样本 < 500:"
echo "   → 增加数据增强的采样数量"
echo ""
echo "4️⃣  如果以上都正常:"
echo "   → 尝试降低NMS的SCORE_THRESH (0.1 → 0.05)"
echo "   → 启用MULTI_CLASSES_NMS: True"
echo ""
echo "=========================================="