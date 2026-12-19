# V_BEVLaneDet

Monocular 3D lane detection on ApolloSim and OpenLane with two models:

- **BEVLaneDet** (baseline): stride-32 ResNet-34 features lifted to BEV with fully
  connected view transformers (`BEVLaneDet`, `FCTransform_`).
- **V_BEVLaneDet**: stride-16 features sampled into an explicit 3D voxel grid and
  compressed to BEV (`BEVLaneDetVoxUpscaled`). `BEVLaneDetVoxUpscaledGPU` does the
  voxel projection on the GPU (`GPUVoxelProjection`) instead of in the data
  pipeline (`Voxel_Generator_Cont`); it loads the same checkpoints.

## Layout

```
bevlanedet/            models, datasets, transforms, evaluation, hooks
configs/_base_/        shared settings (commons, datasets, models, schedule, runtime)
configs/bevlanedet/
  main_configs/        one config per model and dataset/split
  bench_*.py           forward-latency benchmark configs
logs2/                 training logs of the reported runs
tools/
  train.py, test.py
  analysis_tools/      benchmark_forward.py, check_gpu_projection.py
  create_openlane_subset.py, create_openlane_random_subset.py, misc/
```

`feat_downscale` (the backbone stride a model reads) is set once in each model
config: 32 in `bevlanedet_r34.py`, 16 in `bevlanedet_r34_vox_gpu.py`.

## Setup

Python 3.9, PyTorch 2.8 (CUDA 12.8), mmengine 0.10.7, mmcv 2.1.0, mmdet 3.3.0
(see `requirements.txt`). mmcv was built from source (commit `57c4e25`).

```
pip install -e .
```

Data is expected under `data/` (`data/Apollo_Sim_3D_Lane_Release/`,
`data/OpenLane/`) and checkpoints under `checkpoints2/`; both are git-ignored.

## Usage

```
# train (work dirs default to ./work_dirs_train/<config>)
python tools/train.py configs/bevlanedet/main_configs/vox_gpu_apollo_standard.py

# evaluate
python tools/test.py configs/bevlanedet/main_configs/vox_gpu_apollo_standard.py \
    --checkpoint checkpoints2/bevlanedet_vox_r34_apollo_standard_exp1_epoch50.pth

# forward latency on one cached batch
python tools/analysis_tools/benchmark_forward.py configs/bevlanedet/bench_vox_gpu_apollo.py \
    --checkpoint checkpoints2/bevlanedet_vox_r34_apollo_standard_exp1_epoch50.pth

# CPU vs GPU voxel projection parity
python tools/analysis_tools/check_gpu_projection.py --num-samples 50
```

Ablations: the no-virtual-camera runs set `use_virtual_cam=False` in the dataset
`vc_config`. The logged no-FV run (`*_without_fv_*`) removed the front-view loss
in code; setting `fv_loss_seg_weight=0` and `fv_loss_embed_weight=0` in the model
config drops its gradient, though the FV head still runs.
