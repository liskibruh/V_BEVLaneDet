from mmengine.config import read_base

with read_base():
    from .._base_.datasets.apollosim_synthetic_lanes import *
    from .._base_.models.bevlanedet_r34 import *
    from .._base_.schedulers.schedule_2x import *
    from .._base_.default_runtime import *

# The baseline (BEVLaneDet) is built for stride-32 features: its checkpoints
# were trained with commons.feat_downscale = 32 (FC view transformers of
# 18x32 / 9x16 cells), but commons.py now sets 16 for the voxel model.
# Restore the stride-32 sizes so bevlanedet_base_r34_* checkpoints load.
feat_downscale = 32
model['s32_view_transformer']['image_featmap_size'] = (
    512, input_shape[0] // feat_downscale, input_shape[1] // feat_downscale)
model['s64_view_transformer']['image_featmap_size'] = (
    1024, input_shape[0] // (feat_downscale * 2), input_shape[1] // (feat_downscale * 2))

default_scope = 'mmdet'

custom_imports = dict(
    imports=[
        'bevlanedet',
    ],
    allow_failed_imports=False
)

work_dir = './work_dirs_bench/bench_baseline_apollo'

randomness = dict(
    seed=42,
    deterministic=False
)

test_evaluator = val_evaluator
test_dataloader = val_dataloader

visualizer = dict(
    type='Visualizer',
    name='visualizer',
    vis_backends=[dict(type='LocalVisBackend')],
)
