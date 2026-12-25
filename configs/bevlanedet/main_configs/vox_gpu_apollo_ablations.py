"""For running ablations on BEVLaneDet-Vox (GPU voxel projection) on ApolloSim."""
from mmengine.config import read_base

with read_base():
    from ..._base_.datasets.apollosim_synthetic_lanes_vox_gpu import *
    from ..._base_.models.bevlanedet_r34_vox_gpu import *
    from ..._base_.schedulers.schedule_2x import *
    from ..._base_.default_runtime import *
    

# ---- ablations ------------------------------------------------------------
mean_or_reshape_compression = "reshape"        # 'mean' or 'reshape'
with_mlp_mixer = True
with_centerness_weighting = False
with_height_weighting = False
with_virtual_cam = True
with_aux_fv_head = True


model['type'] = "BEVLaneDetVoxUpscaledGPUAblations"

# Height-aware sampling needs no change to the view transformer: both
# ExplicitVoxelProjectionBilinear (V1) and ...V2 accept the height
# distribution that the model passes when with_height_weighting is True.

# The dataset pipelines got their own copy of vc_config when the base config
# loaded: set the flag on every transform that takes a vc_config.
vc_config['use_virtual_cam'] = with_virtual_cam
for _transform in train_dataloader['dataset']['pipeline'] + val_dataloader['dataset']['pipeline']:
    if 'vc_config' in _transform:
        _transform['vc_config']['use_virtual_cam'] = with_virtual_cam
del _transform

if not with_aux_fv_head:
    del model['fv_lane_head']

model.update(
    dict(
        mean_or_reshape_compression=mean_or_reshape_compression,
        with_mlp_mixer=with_mlp_mixer,
        with_centerness_weighting=with_centerness_weighting,
        with_height_weighting=with_height_weighting,
        with_aux_fv_head=with_aux_fv_head,
        
        # for building centerness weight map
        x_range=x_range,
        y_range=y_range,
        meter_per_pixel=meter_per_pixel,
        normalize_centerness=True
    )
)

# ---- data: ApolloSim split -------------------------------------------------
train_ann_path = 'data_splits/standard/train.json'
val_ann_path = 'data_splits/standard/test.json'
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

# example work_dir name: vox_gpu_apollo_ablation_mean00001
work_dir = (
    f'./work_dirs_train/vox_gpu_apollo_standard_'
    f'{mean_or_reshape_compression}'
    f'{int(with_mlp_mixer)}'
    f'{int(with_centerness_weighting)}'
    f'{int(with_height_weighting)}'
    f'{int(with_virtual_cam)}'
    f'{int(with_aux_fv_head)}'
)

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
