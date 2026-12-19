"""Train BEVLaneDet-Vox (GPU voxel projection) on ApolloSim, split: rare_subset."""
from mmengine.config import read_base

with read_base():
    from ..._base_.datasets.apollosim_synthetic_lanes_vox_gpu import *
    from ..._base_.models.bevlanedet_r34_vox_gpu import *
    from ..._base_.schedulers.schedule_2x import *
    from ..._base_.default_runtime import *

# ---- data: ApolloSim split -------------------------------------------------
train_ann_path = 'data_splits/rare_subset/train.json'
val_ann_path = 'data_splits/rare_subset/test.json'
train_dataloader['dataset']['ann_file'] = train_ann_path
val_dataloader['dataset']['ann_file'] = val_ann_path
val_evaluator['visualize'] = False

default_scope = 'mmdet'

custom_imports = dict(
    imports=[
        'bevlanedet',
    ],
    allow_failed_imports=False
)

work_dir = './work_dirs_train/vox_gpu_apollo_rare'

randomness = dict(
    seed=42,
    deterministic=False
)

load_from = None

test_evaluator = val_evaluator
test_dataloader = val_dataloader

visualizer = dict(
    type='Visualizer',
    name='visualizer',
    vis_backends=[dict(type='LocalVisBackend')],
)

# centerness-weighted segmentation loss
model.update(
    type='BEVLaneDetVoxUpscaledGPUCenterness',
    bev_x_range=x_range,
    bev_y_range=y_range,
    bev_res=meter_per_pixel,
    normalize_centerness=True,
)