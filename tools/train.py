import argparse
import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.utils import import_modules_from_strings
from mmengine.registry import init_default_scope


def parse_args():
    parser = argparse.ArgumentParser(description='Train BEVLaneDet / V_BEVLaneDet')
    parser.add_argument(
        'config',
        help='Path to the training config file')
    parser.add_argument(
        '--work-dir',
        help='Directory to save logs and checkpoints')
    parser.add_argument(
        '--resume',
        help='Resume training from the latest checkpoint')
    parser.add_argument(
        '--amp',
        action='store_true',
        help='Enable AMP training')
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config
    cfg = Config.fromfile(args.config)

    if cfg.get('custom_imports', None):
        import_modules_from_strings(**cfg['custom_imports'])

    # Override work directory from command line
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir

    # Enable AMP if requested
    if args.amp:
        if 'optim_wrapper' not in cfg:
            cfg.optim_wrapper = dict(
                type='AmpOptimWrapper',
                loss_scale='dynamic'
            )
        else:
            cfg.optim_wrapper.type = 'AmpOptimWrapper'
            cfg.optim_wrapper.loss_scale = 'dynamic'

    init_default_scope(cfg.get('default_scope', 'mmdet'))

    # Build runner from config
    runner = Runner.from_cfg(cfg)

    from bevlanedet.provenance import code_provenance
    runner.logger.info(code_provenance())

    # Resume from latest checkpoint if requested
    if args.resume:
        _original_torch_load = torch.load

        def torch_load_compat(*args, **kwargs):
            kwargs.setdefault('weights_only', False)
            return _original_torch_load(*args, **kwargs)

        torch.load = torch_load_compat

        runner.resume(filename=args.resume)

    # Start training
    runner.train()


if __name__ == '__main__':
    main()
