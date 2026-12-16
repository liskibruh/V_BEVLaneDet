"""Train BEVLaneDet (baseline) on OpenLane (lane3d_300).

Uses the same dataset config as the logged baseline OpenLane run
(logs2/train_bevlanedet_base_openlane_exp1_*.log): openlane_vox.py, whose
pipeline includes Voxel_Generator_Cont. That run had feat_downscale = 32
everywhere, including in Voxel_Generator_Cont, so it is set to 32 here too.

Self-contained: does not depend on the feat_downscale value in
configs/_base_/commons.py (which is set for the voxel model).
"""
from mmengine.config import read_base

with read_base():
    from ..._base_.datasets.openlane_vox import *
    from ..._base_.models.bevlanedet_r34 import *
    from ..._base_.schedulers.schedule_2x import *
    from ..._base_.default_runtime import *

# ---- model: stride-32 features ---------------------------------------------
# The baseline is built for stride-32 features (FC view transformers of
# 18x32 / 9x16 cells), as in bench_baseline_apollo.py and the
# bevlanedet_base_r34_* checkpoints.
feat_downscale = 32
model['s32_view_transformer']['image_featmap_size'] = (
    512, input_shape[0] // feat_downscale, input_shape[1] // feat_downscale)
model['s64_view_transformer']['image_featmap_size'] = (
    1024, input_shape[0] // (feat_downscale * 2), input_shape[1] // (feat_downscale * 2))
for __pipeline in (train_pipeline, val_pipeline,
                   train_dataloader['dataset']['pipeline'],
                   val_dataloader['dataset']['pipeline']):
    for __t in __pipeline:
        if __t['type'] == 'Voxel_Generator_Cont':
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

work_dir = './work_dirs_train/baseline_openlane'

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
