# -*- coding: utf-8 -*-
import pickle
import numpy as np

# Check GT database
db_path = 'data/kitti_pseudo/kitti_dbinfos_train_custom_seguv.pkl'
with open(db_path, 'rb') as f:
    db_infos = pickle.load(f)

print('='*60)
print('GT Database Statistics:')
print('='*60)
for cls_name in ['Car', 'Pedestrian', 'Cyclist']:
    if cls_name in db_infos:
        samples = db_infos[cls_name]
        print('\n%s:' % cls_name)
        print('  Total samples: %d' % len(samples))
        if len(samples) > 0:
            point_counts = [s['num_points_in_gt'] for s in samples]
            print('  Point count - Min: %d, Max: %d, Mean: %.1f' % (min(point_counts), max(point_counts), np.mean(point_counts)))
            min_points_ped_cyc = 1
            valid_samples = [s for s in samples if s['num_points_in_gt'] >= min_points_ped_cyc]
            print('  Valid samples (>=%d points): %d' % (min_points_ped_cyc, len(valid_samples)))
    else:
        print('\n%s: NOT FOUND in database!' % cls_name)