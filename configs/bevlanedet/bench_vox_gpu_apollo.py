from mmengine.config import read_base

with read_base():
    from .._base_.datasets.apollosim_synthetic_lanes_vox_gpu import *
    from .._base_.models.bevlanedet_r34_vox_gpu import *
    from .._base_.schedulers.schedule_2x import *
    from .._base_.default_runtime import *

default_scope = 'mmdet'

custom_imports = dict(
    imports=[
        'bevlanedet',
    ],
    allow_failed_imports=False
)

work_dir = './work_dirs_bench/bench_vox_gpu_apollo'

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
