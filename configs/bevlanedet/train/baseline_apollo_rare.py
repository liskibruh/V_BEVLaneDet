"""Train BEVLaneDet (baseline) on ApolloSim, split: rare_subset.

Self-contained: does not depend on the feat_downscale value in
configs/_base_/commons.py (which is set for the voxel model).
"""
from mmengine.config import read_base

with read_base():
    from ..._base_.datasets.apollosim_synthetic_lanes import *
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

work_dir = './work_dirs_train/baseline_apollo_rare'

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
