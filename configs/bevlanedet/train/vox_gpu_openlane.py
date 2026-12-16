"""Train BEVLaneDet-Vox (GPU voxel projection) on OpenLane (lane3d_300).

Self-contained: sets feat_downscale = 16 explicitly wherever it is used,
instead of relying on the value in configs/_base_/commons.py.
"""
from mmengine.config import read_base

with read_base():
    from ..._base_.datasets.openlane_vox_gpu import *
    from ..._base_.models.bevlanedet_r34_vox_gpu import *
    from ..._base_.schedulers.schedule_2x import *
    from ..._base_.default_runtime import *

# ---- model / voxel calibration: stride-16 features -------------------------
feat_downscale = 16
model['voxel_projection']['feat_downscale'] = feat_downscale
for __pipeline in (train_pipeline, val_pipeline,
                   train_dataloader['dataset']['pipeline'],
                   val_dataloader['dataset']['pipeline']):
    for __t in __pipeline:
        if __t['type'] == 'VoxelCalibInfo':
            __t['feat_downscale'] = feat_downscale

# ---- data: OpenLane lane3d_300 ---------------------------------------------
train_ann_path = 'lane3d_300/training/'
val_ann_path = 'lane3d_300/validation/'
train_dataloader['dataset']['ann_dir'] = train_ann_path
val_dataloader['dataset']['ann_dir'] = val_ann_path
val_evaluator['visualize'] = False

default_scope = 'mmdet'

custom_imports = dict(
    imports=[
        'bevlanedet',
    ],
    allow_failed_imports=False
)

work_dir = './work_dirs_train/vox_gpu_openlane'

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
