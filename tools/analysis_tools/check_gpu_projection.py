"""Parity test: CPU ``Voxel_Generator_Cont`` vs. on-GPU ``GPUVoxelProjection``.

For N test samples of each dataset, runs
  * the old test pipeline (``*_vox.py``, with ``Voxel_Generator_Cont``), and
  * the new test pipeline (``*_vox_gpu.py``, with ``VoxelCalibInfo``)
    -> pseudo_collate -> ``CustomDataPreprocessorCalib`` -> ``GPUVoxelProjection``
and compares the raw projected coordinates (before any sampler normalisation)
and the validity masks.

The GPU projection runs under ``torch.cuda.set_sync_debug_mode("error")``, so
any host-device sync inside it raises.

Example (data lives in another checkout):
    python tools/analysis_tools/check_gpu_projection.py \
        --apollo-root ../BEVLaneDet2/data/Apollo_Sim_3D_Lane_Release/ \
        --openlane-root ../BEVLaneDet2/data/OpenLane/
"""
import argparse
import os.path as osp

import numpy as np
import torch

import bevlanedet  # noqa: F401  (registers custom modules)
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from mmdet.registry import DATASETS, MODELS

REPO = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
CFG_DIR = osp.join(REPO, 'configs', '_base_')

DATASETS_TO_CHECK = {
    'ApolloSim': ('apollosim_synthetic_lanes_vox.py',
                  'apollosim_synthetic_lanes_vox_gpu.py', 'apollo_root'),
    'OpenLane': ('openlane_vox.py', 'openlane_vox_gpu.py', 'openlane_root'),
}


def parse_args():
    p = argparse.ArgumentParser(description='CPU vs GPU voxel projection parity')
    p.add_argument('--apollo-root', default=None,
                   help='override data_root of the ApolloSim configs')
    p.add_argument('--openlane-root', default=None,
                   help='override data_root of the OpenLane configs')
    p.add_argument('--model-config',
                   default=osp.join(CFG_DIR, 'models', 'bevlanedet_r34_vox_gpu.py'))
    p.add_argument('--num-samples', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=10)
    p.add_argument('--coord-tol', type=float, default=1e-3)
    p.add_argument('--only', choices=list(DATASETS_TO_CHECK), default=None)
    return p.parse_args()


def build_test_dataset(cfg_path, data_root):
    cfg = Config.fromfile(cfg_path)
    ds_cfg = cfg.val_dataloader.dataset
    if data_root is not None:
        ds_cfg.data_root = data_root
    return DATASETS.build(ds_cfg)


def check_dataset(name, old_cfg, new_cfg, data_root, model_cfg, args, device):
    old_ds = build_test_dataset(osp.join(CFG_DIR, 'datasets', old_cfg), data_root)
    new_ds = build_test_dataset(osp.join(CFG_DIR, 'datasets', new_cfg), data_root)
    assert len(old_ds) == len(new_ds)

    n = min(args.num_samples, len(old_ds))
    # spread the samples over the whole test split
    indices = np.unique(np.linspace(0, len(old_ds) - 1, n).round().astype(int))

    preproc = MODELS.build(model_cfg.data_preprocessor).to(device)
    proj = MODELS.build(model_cfg.voxel_projection).to(device).eval()

    max_diff = 0.0
    total_valid_cpu = total_valid_gpu = total_mismatch = total_voxels = 0
    worst = []
    mismatch_examples = []

    for start in range(0, len(indices), args.batch_size):
        batch_idx = indices[start:start + args.batch_size]

        cpu_uv, cpu_mask, packed = [], [], []
        for i in batch_idx:
            old = old_ds[int(i)]
            cpu_uv.append(old['inputs']['voxel_proj_index'])
            cpu_mask.append(old['inputs']['voxel_valid_mask'])
            packed.append(new_ds[int(i)])

        data = preproc(pseudo_collate(packed), training=False)
        inp = data['inputs']

        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode('error')
        try:
            with torch.no_grad():
                gpu_uv, gpu_mask = proj(
                    inp['voxel_calib_K'], inp['voxel_calib_ground2cam'],
                    inp['voxel_calib_H_vc'], inp['voxel_calib_feat_scale'])
        finally:
            torch.cuda.set_sync_debug_mode('default')

        cpu_uv = torch.stack(cpu_uv).to(device=device, dtype=torch.float32)
        cpu_mask = torch.stack(cpu_mask).to(device=device, dtype=torch.bool)
        assert gpu_uv.shape == cpu_uv.shape, (gpu_uv.shape, cpu_uv.shape)
        assert gpu_mask.shape == cpu_mask.shape, (gpu_mask.shape, cpu_mask.shape)
        assert gpu_uv.dtype == torch.float32 and gpu_mask.dtype == torch.bool

        both = cpu_mask & gpu_mask
        diff = (gpu_uv - cpu_uv).abs().amax(dim=1)          # (B, N)
        diff = torch.where(both, diff, torch.zeros_like(diff))
        per_sample = diff.amax(dim=1).cpu().numpy()
        max_diff = max(max_diff, float(per_sample.max()))

        mism = cpu_mask ^ gpu_mask
        total_mismatch += int(mism.sum())
        total_valid_cpu += int(cpu_mask.sum())
        total_valid_gpu += int(gpu_mask.sum())
        total_voxels += cpu_mask.numel()

        # invalid voxels must be exactly 0 in the GPU output
        assert float(gpu_uv.masked_select(~gpu_mask.unsqueeze(1)
                                          .expand_as(gpu_uv)).abs().sum()) == 0.0

        for b, i in enumerate(batch_idx):
            worst.append((float(per_sample[b]), int(i)))
            for j in torch.nonzero(mism[b]).flatten()[:3].tolist():
                mismatch_examples.append(
                    (int(i), j, bool(cpu_mask[b, j]),
                     cpu_uv[b, :, j].tolist(), gpu_uv[b, :, j].tolist()))

    worst.sort(reverse=True)
    print(f'\n=== {name}: {len(indices)} test samples '
          f'(indices {indices[0]}..{indices[-1]} of {len(old_ds)})')
    print(f'  voxels / sample            : {proj.num_voxels}')
    print(f'  valid (CPU / GPU)          : {total_valid_cpu} / {total_valid_gpu} '
          f'({100.0 * total_valid_cpu / total_voxels:.2f}% of all voxels)')
    print(f'  max |coord diff| (valid)   : {max_diff:.3e} feature px '
          f'({"PASS" if max_diff < args.coord_tol else "FAIL"}, tol {args.coord_tol})')
    print(f'  worst samples (diff, idx)  : '
          + ', '.join(f'({d:.2e}, {i})' for d, i in worst[:3]))
    print(f'  mask mismatches            : {total_mismatch} '
          f'({total_mismatch / max(1, len(indices)):.2f} per sample)')
    feat_w, feat_h = proj.featW, proj.featH
    for i, j, cpu_valid, c, g in mismatch_examples[:10]:
        print(f'    sample {i} voxel {j}: CPU valid={cpu_valid} '
              f'CPU uv=({c[0]:.6f}, {c[1]:.6f}) GPU uv=({g[0]:.6f}, {g[1]:.6f}) '
              f'[bounds u<{feat_w}, v<{feat_h}]')
    return max_diff, total_mismatch


def main():
    args = parse_args()
    assert torch.cuda.is_available(), 'needs a CUDA device'
    init_default_scope('mmdet')
    device = torch.device('cuda')
    print(f'bevlanedet imported from: {bevlanedet.__file__}')

    model_cfg = Config.fromfile(args.model_config).model

    results = {}
    for name, (old_cfg, new_cfg, root_arg) in DATASETS_TO_CHECK.items():
        if args.only and name != args.only:
            continue
        results[name] = check_dataset(name, old_cfg, new_cfg,
                                      getattr(args, root_arg), model_cfg,
                                      args, device)

    print('\n=== summary')
    for name, (d, m) in results.items():
        print(f'  {name:10s} max coord diff {d:.3e} px, mask mismatches {m}')


if __name__ == '__main__':
    main()
