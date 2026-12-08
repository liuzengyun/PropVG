"""Evaluate a range of archived AerialVG checkpoints on one CUDA device.

Import the experiment's archived source/config and reuse its original evaluator.
No training, configuration-file edits, or checkpoint writes are performed.
"""
import argparse
import gc
import hashlib
import os
from pathlib import Path
import sys
import time
import warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment')
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--end', type=int, required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not 1 <= args.start <= args.end or args.batch_size < 1 or args.workers < 0:
        parser.error('Invalid epoch range, batch size or worker count')
    root = Path(__file__).resolve().parents[2]
    os.chdir(str(root))
    experiment = Path(args.experiment).resolve()
    output = Path(args.output).resolve()
    configs = list(experiment.glob('*_PropVG-aerialvg.py'))
    if len(configs) != 1 or not (experiment/'propvg').is_dir():
        raise ValueError('Expected one archived AerialVG config and propvg source')
    if output.exists():
        raise FileExistsError('Refusing to overwrite '+str(output))
    checkpoints = [(epoch, experiment/('epoch_%d.pth' % epoch))
                   for epoch in range(args.start, args.end+1)]
    for _, path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(path)

    warnings.filterwarnings('ignore')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    sys.path.insert(0, str(experiment))
    import torch
    import propvg
    from mmcv import Config
    from propvg.apis import evaluate_model, set_random_seed
    from propvg.datasets import build_dataset, build_dataloader
    from propvg.datasets.aerialvg_pipeline import LoadAerialVGAnnotations  # noqa: F401
    from propvg.models import build_model
    from propvg.utils import get_root_logger

    if Path(propvg.__file__).resolve().parent != experiment/'propvg':
        raise RuntimeError('Archived propvg source was not imported')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    cfg = Config.fromfile(str(configs[0]))
    if cfg.dataset != 'AerialVG' or cfg.get('ema', False) or cfg.get('use_fp16', False):
        raise ValueError('This tool expects AerialVG, ema=False, use_fp16=False')
    cfg.distributed, cfg.rank, cfg.world_size = False, 0, 1
    cfg.data.samples_per_gpu, cfg.data.workers_per_gpu = args.batch_size, args.workers
    cfg.model.vis_enc.pretrain = None  # Complete task checkpoints contain BEiT-3.
    cfg.model.process_visual = False
    dataset = build_dataset(cfg.data[args.split])
    if dataset.which_set != args.split:
        raise ValueError('Dataset which_set differs from requested split')
    annotation_path = Path(cfg.data[args.split].annsfile)
    if cfg.data[args.split].get('teacher_annsfile'):
        raise ValueError('Teacher annotations must not be used for evaluation')
    torch.set_num_threads(2)

    def reset_seed():
        set_random_seed(int(cfg.get('seed', 6666)),
                        deterministic=cfg.get('deterministic', False),
                        strict=cfg.get('strict_reproducibility', False))

    reset_seed()
    loader = build_dataloader(cfg, dataset)
    model = build_model(cfg.model, word_emb=dataset.word_emb, num_token=dataset.num_token)
    model = model.cuda().eval()
    logger = get_root_logger()
    output.parent.mkdir(parents=True, exist_ok=True)
    overall_start = time.time()
    with output.open('x', encoding='utf-8', buffering=1) as handle:
        header = [
            'Archived checkpoint evaluation (single GPU; all metrics in percent)',
            'Experiment: '+str(experiment),
            'Configuration: '+str(configs[0]),
            'Config SHA256: '+hashlib.sha256(configs[0].read_bytes()).hexdigest(),
            'Imported source: '+str(propvg.__file__),
            'Split: '+args.split,
            'Annotation: '+str(annotation_path),
            'Annotation SHA256: '+hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
            'Samples: '+str(len(dataset)),
            'GPU: '+str(os.environ.get('CUDA_VISIBLE_DEVICES', 'default')),
            'Batch size: '+str(args.batch_size),
            'Ground-truth boxes are evaluator-only, removed before model inference.',
            'Metrics/ranking/postprocessing: original archived evaluate_model.',
            '',
            'Epoch\tTop1_Acc@0.5(%)\tTop5_Acc@0.5(%)\tBox_mIoU(%)\tSeconds\tCheckpoint',
        ]
        handle.write('\n'.join(header)+'\n')
        try:
            for epoch, path in checkpoints:
                started = time.time()
                print('\nEvaluating epoch %d [%d/%d]: %s' %
                      (epoch, epoch-args.start+1, len(checkpoints), path), flush=True)
                checkpoint = torch.load(str(path), map_location='cpu')
                if not isinstance(checkpoint, dict) or 'state_dict' not in checkpoint:
                    raise ValueError('Expected a training checkpoint: '+str(path))
                if int(checkpoint.get('epoch', -2))+1 != epoch:
                    raise ValueError('Checkpoint epoch metadata differs from filename: '+str(path))
                state = {key[7:] if key.startswith('module.') else key: value
                         for key, value in checkpoint['state_dict'].items()}
                model.load_state_dict(state, strict=True)
                del checkpoint, state
                gc.collect()
                reset_seed()
                top1, top5, miou = evaluate_model(args.split, cfg, model, loader)
                seconds = time.time()-started
                handle.write('%d\t%.6f\t%.6f\t%.6f\t%.2f\t%s\n' %
                             (epoch, top1, top5, miou, seconds, path.name))
                handle.flush()
                os.fsync(handle.fileno())
                logger.info('Epoch %d test: Top1=%.4f%% Top5=%.4f%% box_mIoU=%.4f%%; saved to %s',
                            epoch, top1, top5, miou, output)
            handle.write('\nCompleted: %d/%d checkpoints; elapsed %.2f seconds.\n' %
                         (len(checkpoints), len(checkpoints), time.time()-overall_start))
        except BaseException as error:
            handle.write('\nINCOMPLETE: %s: %s\n' % (type(error).__name__, error))
            raise
    print('Completed all checkpoints: '+str(output), flush=True)


if __name__ == '__main__':
    main()
