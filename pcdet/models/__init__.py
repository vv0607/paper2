from collections import namedtuple

import numpy as np
import torch

from .detectors import build_detector
# from torch.cuda.amp import autocast as autocast


def build_network(model_cfg, num_class, dataset):
    model = build_detector(
        model_cfg=model_cfg, num_class=num_class, dataset=dataset
    )
    return model


def load_data_to_gpu(batch_dict):
    for key, val in batch_dict.items():
        if not isinstance(val, np.ndarray):
            continue 
        # 🔥 添加空数组检查
        if val.size == 0:
            batch_dict[key] = torch.zeros(0).cuda()
            continue
            
        try:
            batch_dict[key] = torch.from_numpy(val).float().cuda()
        except TypeError as e:
            print(f"Warning: Cannot convert {key} to tensor, dtype: {val.dtype}")
            continue
        if key in ['frame_id', 'metadata', 'calib', 'image_shape']:
            continue
        batch_dict[key] = torch.from_numpy(val).float().cuda()


def model_fn_decorator():
    ModelReturn = namedtuple('ModelReturn', ['loss', 'tb_dict', 'disp_dict', 'loss_rpn', 'loss_rcnn'])

    def model_func(model, batch_dict):
        load_data_to_gpu(batch_dict)
        ret_dict, tb_dict, disp_dict = model(batch_dict)

        # 🔥 修改这部分 - 兼容不同的loss键名
        loss = ret_dict.get('loss', None)
        
        if loss is None:
            # 如果没有总loss，手动计算
            loss = 0
            if 'loss_rpn' in ret_dict:
                loss = loss + ret_dict['loss_rpn'].mean()
            if 'loss_rcnn' in ret_dict:
                loss = loss + ret_dict['loss_rcnn'].mean()
            
            # 如果还是没有loss，尝试其他键名
            if loss == 0:
                for key in ret_dict.keys():
                    if 'loss' in key.lower():
                        loss = loss + ret_dict[key].mean()
        
        # 分别获取各部分loss（用于记录）
        loss_rpn = ret_dict.get('loss_rpn', torch.tensor(0.0).cuda()).mean()
        loss_rcnn = ret_dict.get('loss_rcnn', torch.tensor(0.0).cuda()).mean()
        
        # 🔥 如果是单阶段模型，可能只有一个loss
        if 'loss_rpn' not in ret_dict and 'loss_rcnn' not in ret_dict:
            # 所有loss都算作rpn loss
            loss_rpn = loss
            loss_rcnn = torch.tensor(0.0).cuda()

        tb_dict = {
            'loss': loss.item(),
            'loss_rpn': loss_rpn.item() if isinstance(loss_rpn, torch.Tensor) else loss_rpn,
            'loss_rcnn': loss_rcnn.item() if isinstance(loss_rcnn, torch.Tensor) else loss_rcnn,
            **tb_dict
        }

        return loss, tb_dict, disp_dict, loss_rpn, loss_rcnn

    return model_func
