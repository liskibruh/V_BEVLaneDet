# Times the CPU voxel projection (Voxel_Generator / Voxel_Generator_Cont) per frame.
# Place in tools/analysis_tools/ and run with the V-BEVLaneDet config, e.g.:
#   python tools/analysis_tools/benchmark_voxel_proj.py configs/bevlanedet/bevlanedet_r34_base.py `
#       --num-warmup 100 --max-iter 400 --repeat-num 3
import argparse
import time

import numpy as np
import bevlanedet  # noqa: F401  (registers custom modules)
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import DATASETS


def parse_args():
    p = argparse.ArgumentParser(description='Benchmark the CPU voxel projection')
    p.add_argument('config')
    p.add_argument('--num-warmup', type=int, default=100)
    p.add_argument('--max-iter', type=int, default=400)
    p.add_argument('--repeat-num', type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    init_default_scope(cfg.get('default_scope', 'mmdet'))

    dataset = DATASETS.build(cfg.test_dataloader.dataset)
    vox = [t for t in dataset.pipeline.transforms
           if type(t).__name__.startswith('Voxel_Generator')]
    assert vox, 'No Voxel_Generator in the test pipeline: is this the voxel config?'
    vox = vox[0]
    print(f'Timing {type(vox).__name__}')

    times = []
    original = vox.transform

    def timed(results):
        t0 = time.perf_counter()
        out = original(results)
        times.append(time.perf_counter() - t0)
        return out

    vox.transform = timed  # BaseTransform.__call__ calls self.transform

    means = []
    n = len(dataset)
    for r in range(args.repeat_num):
        times.clear()
        for i in range(args.num_warmup + args.max_iter):
            dataset[i % n]
        t = np.array(times[args.num_warmup:]) * 1000.0
        means.append(t.mean())
        print(f'run {r + 1}: mean {t.mean():.2f} ms, median {np.median(t):.2f} ms, '
              f'p95 {np.percentile(t, 95):.2f} ms over {len(t)} frames')
    print(f'overall mean of {args.repeat_num} runs: {np.mean(means):.2f} ms per frame')


if __name__ == '__main__':
    main()