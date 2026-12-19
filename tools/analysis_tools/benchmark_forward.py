"""Time the network forward pass (``model._forward``) on one cached batch.

The data pipeline and ``data_preprocessor`` run once, outside the timed
region: one real test sample is loaded, preprocessed and kept on the GPU,
then ``model._forward(inputs)`` is timed in two ways, each with its own
warm-up, in every run:

* GPU time (pipelined): CUDA events recorded around each ``_forward`` and a
  single synchronize after the loop. The CPU may queue the next iteration
  while the GPU is still busy, so this is GPU execution time per forward,
  not end-to-end latency.
* Latency: wall-clock time per iteration with ``torch.cuda.synchronize()``
  on both sides of ``_forward``, i.e. what one isolated inference costs,
  including Python/launch overhead.

FP32, no conv-BN fusion, ``cudnn.benchmark = False``. TF32 is disabled by
default (``--tf32 off``).

Example::

    python tools/analysis_tools/benchmark_forward.py \
        configs/bevlanedet/bench_baseline_apollo.py \
        --checkpoint checkpoints2/bevlanedet_base_r34_apollo_standard_exp1_epoch50.pth \
        --tf32 off --num-warmup 100 --num-iter 500 --repeat-num 3
"""
import argparse
import logging
import os
import os.path as osp
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import bevlanedet  # noqa: F401  (registers the bevlanedet modules)
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from mmengine.utils import mkdir_or_exist
from mmdet.registry import DATASETS, MODELS


def parse_args():
    parser = argparse.ArgumentParser(
        description='Time model._forward on one cached, preprocessed batch')
    parser.add_argument('config', help='config file path')
    parser.add_argument('--checkpoint', required=True, help='checkpoint file')
    parser.add_argument('--num-warmup', type=int, default=100,
                        help='warm-up iterations before each timed run')
    parser.add_argument('--num-iter', type=int, default=500,
                        help='timed iterations per run')
    parser.add_argument('--repeat-num', type=int, default=3,
                        help='number of timed runs')
    parser.add_argument('--tf32', choices=('on', 'off'), default='off',
                        help='allow TF32 in cuDNN convolutions and CUDA '
                        'matmuls (default: off, i.e. strict FP32)')
    parser.add_argument('--work-dir',
                        help='where benchmark_forward.log is written '
                        '(default: the config work_dir)')
    return parser.parse_args()


def setup_logger(log_file):
    logger = logging.getLogger('benchmark_forward')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter('%(message)s')
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    file = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file.setFormatter(fmt)
    logger.addHandler(stream)
    logger.addHandler(file)
    # Python warnings also go to the log file.
    logging.captureWarnings(True)
    warn_logger = logging.getLogger('py.warnings')
    warn_file = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    warn_file.setFormatter(logging.Formatter('WARNING: %(message)s'))
    warn_logger.addHandler(warn_file)
    warn_logger.addHandler(logging.StreamHandler(sys.stderr))
    return logger


def gpu_driver_version():
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=driver_version',
             '--format=csv,noheader'],
            capture_output=True, text=True, timeout=30)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 \
            else f'unknown ({out.stderr.strip()})'
    except (OSError, subprocess.SubprocessError, IndexError) as e:
        return f'unknown ({e})'


def describe(obj, indent='  '):
    """Return lines describing a (nested) tuple/list/dict of tensors."""
    lines = []
    if torch.is_tensor(obj):
        lines.append(f'{indent}Tensor{tuple(obj.shape)} {obj.dtype} '
                     f'{obj.device}')
    elif isinstance(obj, (tuple, list)):
        lines.append(f'{indent}{type(obj).__name__} of {len(obj)}:')
        for item in obj:
            lines.extend(describe(item, indent + '  '))
    elif isinstance(obj, dict):
        lines.append(f'{indent}dict with {len(obj)} keys:')
        for k, v in obj.items():
            sub = describe(v, indent + '    ')
            lines.append(f'{indent}  {k}:')
            lines.extend(sub)
    else:
        lines.append(f'{indent}{type(obj).__name__}')
    return lines


def load_checkpoint_strict(model, path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    # Raises on any missing or unexpected key.
    model.load_state_dict(state, strict=True)


def check_forward_outputs(model, inputs, logger):
    """Run _forward once in eval mode and report what it computes."""
    calls = {}
    hooks = []
    for name in ('backbone', 'fv_lane_head', 'bev_lane_head',
                 's32_view_transformer', 's64_view_transformer',
                 'voxel_projection', 'view_transformer',
                 'height_distr_branch', 'height_compressor', 'mlp_mixer'):
        module = getattr(model, name, None)
        if module is None:
            continue
        calls[name] = 0

        def hook(_m, _i, _o, name=name):
            calls[name] += 1
        hooks.append(module.register_forward_hook(hook))

    with torch.inference_mode():
        out = model._forward(inputs)
    torch.cuda.synchronize()
    for h in hooks:
        h.remove()

    logger.info(f'model.training = {model.training}')
    logger.info('_forward(inputs) returns:')
    for line in describe(out):
        logger.info(line)
    logger.info('submodule calls during one _forward: ' + ', '.join(
        f'{k}={v}' for k, v in calls.items()))
    fv_calls = calls.get('fv_lane_head', 0)
    bev_calls = calls.get('bev_lane_head', 0)
    bev_only = fv_calls == 0 and bev_calls == 1
    logger.info(f'BEV outputs only (no FV head): {bev_only}')
    if not bev_only:
        logger.info('WARNING: _forward does not return only the BEV outputs')
    return out


def warmup(model, inputs, num_warmup):
    for _ in range(num_warmup):
        model._forward(inputs)
    torch.cuda.synchronize()


def timed_run_gpu(model, inputs, num_warmup, num_iter):
    """GPU time (pipelined): CUDA events, one synchronize after the loop."""
    with torch.inference_mode():
        warmup(model, inputs, num_warmup)

        torch.cuda.reset_peak_memory_stats()
        starts = [torch.cuda.Event(enable_timing=True)
                  for _ in range(num_iter)]
        ends = [torch.cuda.Event(enable_timing=True)
                for _ in range(num_iter)]
        for i in range(num_iter):
            starts[i].record()
            model._forward(inputs)
            ends[i].record()
        torch.cuda.synchronize()

    times = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)])
    peak = torch.cuda.max_memory_allocated()
    return times, peak


def timed_run_latency(model, inputs, num_warmup, num_iter):
    """Latency: wall clock per iteration, synchronize on both sides."""
    times = np.empty(num_iter, dtype=np.float64)
    with torch.inference_mode():
        warmup(model, inputs, num_warmup)

        torch.cuda.reset_peak_memory_stats()
        for i in range(num_iter):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model._forward(inputs)
            torch.cuda.synchronize()
            times[i] = (time.perf_counter() - t0) * 1000

    peak = torch.cuda.max_memory_allocated()
    return times, peak


def stats(times):
    mean = float(times.mean())
    return dict(mean=mean,
                median=float(np.median(times)),
                p95=float(np.percentile(times, 95)),
                min=float(times.min()),
                max=float(times.max()),
                fps=1000.0 / mean)


def format_stats(s):
    return (f'mean {s["mean"]:.3f} ms, median {s["median"]:.3f} ms, '
            f'p95 {s["p95"]:.3f} ms, min {s["min"]:.3f} ms, '
            f'max {s["max"]:.3f} ms, FPS {s["fps"]:.1f}')


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    work_dir = args.work_dir or cfg.get('work_dir', './work_dirs_bench')
    mkdir_or_exist(work_dir)
    log_file = osp.join(work_dir, 'benchmark_forward.log')
    logger = setup_logger(log_file)

    init_default_scope(cfg.get('default_scope', 'mmdet'))
    torch.backends.cudnn.benchmark = False
    # Set before the model is built, so every kernel sees the same setting.
    use_tf32 = args.tf32 == 'on'
    torch.backends.cudnn.allow_tf32 = use_tf32
    torch.backends.cuda.matmul.allow_tf32 = use_tf32
    precision = 'FP32 with TF32' if use_tf32 else 'FP32 (TF32 disabled)'

    logger.info('=' * 72)
    logger.info(f'benchmark_forward  {time.strftime("%Y-%m-%d %H:%M:%S")}')
    logger.info('=' * 72)
    logger.info(f'command        : {" ".join(sys.argv)}')
    logger.info(f'config         : {osp.abspath(args.config)}')
    logger.info(f'checkpoint     : {osp.abspath(args.checkpoint)}')
    logger.info(f'work_dir       : {osp.abspath(work_dir)}')
    logger.info(f'GPU            : {torch.cuda.get_device_name(0)}')
    logger.info(f'driver         : {gpu_driver_version()}')
    logger.info(f'python         : {platform.python_version()}')
    logger.info(f'torch          : {torch.__version__}')
    logger.info(f'CUDA (torch)   : {torch.version.cuda}')
    logger.info(f'cuDNN          : {torch.backends.cudnn.version()}')
    logger.info(f'cudnn.benchmark: {torch.backends.cudnn.benchmark}')
    logger.info(f'cudnn.deterministic: {torch.backends.cudnn.deterministic}')
    logger.info(f'--tf32         : {args.tf32}')
    logger.info(f'cudnn.allow_tf32: {torch.backends.cudnn.allow_tf32}')
    logger.info(f'cuda.matmul.allow_tf32: '
                f'{torch.backends.cuda.matmul.allow_tf32}')
    logger.info(f'precision      : {precision}, no conv-BN fusion')
    from bevlanedet.provenance import code_provenance
    logger.info(code_provenance())
    logger.info(f'warmup / iter / repeat: {args.num_warmup} / '
                f'{args.num_iter} / {args.repeat_num}')

    # ---- model --------------------------------------------------------
    model = MODELS.build(cfg.model)
    load_checkpoint_strict(model, args.checkpoint)
    logger.info('checkpoint loaded with strict=True')
    model = model.cuda().eval()
    logger.info(f'model type     : {type(model).__name__}')
    if 'feat_downscale' in cfg:
        logger.info(f'feat_downscale : {cfg.feat_downscale}')

    n_trainable = sum(p.numel() for p in model.parameters()
                      if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    fv = getattr(model, 'fv_lane_head', None)
    n_fv = sum(p.numel() for p in fv.parameters()) if fv is not None else 0
    logger.info(f'trainable params: {n_trainable:,} '
                f'(total {n_total:,}; FV head {n_fv:,}, '
                f'so {n_trainable - n_fv:,} without the FV head)')

    # ---- one cached batch ---------------------------------------------
    dl_cfg = cfg.test_dataloader
    logger.info(f'test dataset   : {dl_cfg.dataset.type} '
                f'{dl_cfg.dataset.data_root}{dl_cfg.dataset.ann_file}')
    dataset = DATASETS.build(dl_cfg.dataset)
    loader = DataLoader(dataset, batch_size=1, num_workers=0, shuffle=False,
                        collate_fn=pseudo_collate)
    data = next(iter(loader))
    with torch.inference_mode():
        inputs = model.data_preprocessor(data, training=False)['inputs']
    torch.cuda.synchronize()
    logger.info(f'cached sample  : '
                f'{data["data_samples"][0].metainfo.get("img_path", "?")}')
    logger.info('preprocessed inputs:')
    for line in describe(inputs):
        logger.info(line)
    del data, loader

    # ---- what _forward computes ----------------------------------------
    out = check_forward_outputs(model, inputs, logger)
    del out

    # ---- timing --------------------------------------------------------
    # Each run times GPU time (pipelined) and then latency, each after its
    # own warm-up of --num-warmup iterations.
    gpu_runs, lat_runs, peaks = [], [], []
    for r in range(args.repeat_num):
        times, peak = timed_run_gpu(model, inputs, args.num_warmup,
                                    args.num_iter)
        s = stats(times)
        gpu_runs.append(s)
        peaks.append(peak)
        logger.info(f'run {r + 1}/{args.repeat_num} GPU time (pipelined): '
                    f'{format_stats(s)}, peak mem {peak / 2**20:.1f} MiB')

        times, peak = timed_run_latency(model, inputs, args.num_warmup,
                                        args.num_iter)
        s = stats(times)
        lat_runs.append(s)
        peaks.append(peak)
        logger.info(f'run {r + 1}/{args.repeat_num} latency            : '
                    f'{format_stats(s)}, peak mem {peak / 2**20:.1f} MiB')

    def overall(runs, key):
        return float(np.mean([s[key] for s in runs]))

    logger.info('-' * 72)
    for name, runs in (('GPU time (pipelined)', gpu_runs),
                       ('latency', lat_runs)):
        means = [s['mean'] for s in runs]
        m = overall(runs, 'mean')
        logger.info(f'{name}: overall mean of run means {m:.3f} ms '
                    f'(FPS {1000.0 / m:.1f}; run means '
                    f'{", ".join(f"{x:.3f}" for x in means)}; '
                    f'spread {max(means) - min(means):.3f} ms)')

    # One line per metric, for copying. Each value is averaged over runs.
    lat_mean = overall(lat_runs, 'mean')
    gpu_mean = overall(gpu_runs, 'mean')
    logger.info('=' * 72)
    logger.info(f'SUMMARY ({osp.basename(args.config)}, {precision}, '
                f'{args.repeat_num} runs x {args.num_iter} iter, '
                f'means over runs)')
    logger.info(f'latency mean (ms): {lat_mean:.3f}')
    logger.info(f'latency median (ms): {overall(lat_runs, "median"):.3f}')
    logger.info(f'latency p95 (ms): {overall(lat_runs, "p95"):.3f}')
    logger.info(f'latency FPS: {1000.0 / lat_mean:.1f}')
    logger.info(f'GPU time mean (ms): {gpu_mean:.3f}')
    logger.info(f'GPU time median (ms): {overall(gpu_runs, "median"):.3f}')
    logger.info(f'peak GPU memory (MiB, max_memory_allocated): '
                f'{max(peaks) / 2**20:.1f}')
    logger.info(f'trainable params (with FV head): {n_trainable:,}')
    logger.info(f'trainable params (without FV head): '
                f'{n_trainable - n_fv:,}')
    logger.info('=' * 72)
    logger.info(f'log written to {osp.abspath(log_file)}')


if __name__ == '__main__':
    main()
