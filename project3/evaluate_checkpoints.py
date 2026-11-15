"""Re-evaluate saved checkpoints under the report protocol. No training.

Protocol (every number in the report): sigmoid threshold p = 0.5, logits upsampled (bilinear) to the
native image size, confusion matrix pooled over the whole split, DRIVE counted inside the FOV mask only.
Splits are the fixed ones from the dataset classes (PH2 140/30/30, DRIVE 12/4/4).

    python evaluate_checkpoints.py                       # every *.pt under weights/ (recursive)
    python evaluate_checkpoints.py weights/ablation/*.pt
    python evaluate_checkpoints.py --diagnose --sweep    # + resolution/FOV variants and a threshold sweep

Writes one JSON per distinct checkpoint to results/eval/. Byte-identical checkpoints (e.g. the
"pilot" copies of the uuid-named runs) are evaluated once and listed as aliases.
Then run  python make_tables.py  to build results/summary.csv and results/tables.tex.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

from lib.model.EncDecModel import EncDec
from lib.model.UNetModel import UNet
from lib.dataset.PH2Dataset import PH2
from lib.dataset.DRIVE_Dataset import DRIVE
from measure import collect_counts, metrics

HERE = Path(__file__).resolve().parent
DATASETS = {'ph2': PH2, 'drive': DRIVE}
MODELS = {'UNet': UNet, 'EncDec': EncDec}
SPLIT_SIZES = {'ph2': {'train': 140, 'val': 30, 'test': 30}, 'drive': {'train': 12, 'val': 4, 'test': 4}}
SWEEP = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]

# Name produced by train.py since commit 1b93eba (seed suffix since 6de3eed)
FULL = re.compile(r'^(?P<model>UNet|EncDec)_(?P<dataset>ph2|drive)_(?P<size>\d+)_(?P<loss>bce|focal|wbce)'
                  r'(?P<aug>_aug)?(?P<clicks>_click\S+?)?_e(?P<epochs>\d+)_bs(?P<bs>\d+)_lr(?P<lr>[0-9.e-]+)'
                  r'(?:_s(?P<seed>\d+))?$')
# uuid-named runs from the uncommitted script between f85c588 and 1b93eba (BCE only, no augmentation,
# no seed; epochs / batch size / lr were not recorded). "pilot" files are renamed copies of these.
LEGACY = re.compile(r'^(?P<model>UNet|EncDec)_(?P<dataset>ph2|drive)_(?P<size>\d+)_(?P<tag>pilot|[0-9a-f]{8})$')


def parse(stem):
    m = FULL.match(stem)
    if m:
        d = m.groupdict()
        return {'model': d['model'], 'dataset': d['dataset'], 'size': int(d['size']), 'loss': d['loss'],
                'augment': bool(d['aug']), 'epochs': int(d['epochs']), 'batch_size': int(d['bs']),
                'lr': float(d['lr']), 'seed': None if d['seed'] is None else int(d['seed']),
                'weak': bool(d['clicks']),
                'run_set': 'seeded' if d['seed'] is not None else 'unseeded'}
    m = LEGACY.match(stem)
    if m:
        d = m.groupdict()
        return {'model': d['model'], 'dataset': d['dataset'], 'size': int(d['size']), 'loss': 'bce',
                'augment': False, 'epochs': None, 'batch_size': None, 'lr': None, 'seed': None,
                'weak': False, 'run_set': 'pilot'}
    return None


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoints', nargs='*', type=Path)
    parser.add_argument('--diagnose', action='store_true',
                        help='also store model-resolution / whole-image variants (explains old table numbers)')
    parser.add_argument('--sweep', action='store_true', help='also store counts for thresholds 0.05..0.95')
    parser.add_argument('--out', type=Path, default=HERE / 'results' / 'eval')
    args = parser.parse_args()

    paths = [p.resolve() for p in args.checkpoints] or sorted((HERE / 'weights').rglob('*.pt'))
    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    args.out.mkdir(parents=True, exist_ok=True)
    print(f'Device: {device} | {len(paths)} checkpoint files')

    # Group byte-identical files; prefer the most informative name (uuid name over "pilot")
    by_hash = {}
    for p in paths:
        cfg = parse(p.stem)
        if cfg is None:
            print(f'  skip {p}: name not recognised')
            continue
        if cfg['weak']:
            print(f'  skip {p}: point-supervised run (Part 2)')
            continue
        by_hash.setdefault(md5(p), []).append(p)

    modes = ('native_fov', 'native_whole', 'model_whole', 'model_fov') if args.diagnose else ('native_fov',)
    thresholds = sorted(set([0.5] + (SWEEP if args.sweep else [])))
    datasets = {}
    for h, files in by_hash.items():
        files = sorted(files, key=lambda p: ('pilot' in p.stem, len(str(p))))
        path, cfg = files[0], parse(files[0].stem)
        model = MODELS[cfg['model']]().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))

        record = {'checkpoint': str(path.relative_to(HERE)), 'aliases': [str(p.relative_to(HERE)) for p in files[1:]],
                  'md5': h, 'config': cfg, 'source': 'checkpoint re-evaluation',
                  'protocol': 'p=0.5, native resolution (bilinear logits), pooled over split, DRIVE inside FOV',
                  'checkpoint_epoch': 'last (train.py never saves a best-validation model)',
                  'counts': {}, 'metrics_native': {}}
        for split in ['train', 'val', 'test']:
            key = (cfg['dataset'], cfg['size'], split)
            if key not in datasets:
                ds = DATASETS[cfg['dataset']](split, size=cfg['size'])
                expected = SPLIT_SIZES[cfg['dataset']][split]
                if len(ds) != expected:
                    raise SystemExit(f'{cfg["dataset"]} {split}: found {len(ds)} images, expected {expected}. '
                                     f'Is the data at {DATASETS[cfg["dataset"]].__module__}.DATA_PATH?')
                datasets[key] = ds
            c = collect_counts(model, datasets[key], device, thresholds, modes)
            record['counts'][split] = {m: {str(t): v[:, 0].tolist() for t, v in d.items()} for m, d in c.items()}
            record['metrics_native'][split] = metrics(c['native_fov'][0.5])
        out = args.out / f'{path.stem}.json'
        out.write_text(json.dumps(record, indent=1))
        m = record['metrics_native']
        print(f'  {path.stem:45s} dice train/val/test {m["train"]["dice"]:.4f} / {m["val"]["dice"]:.4f} / '
              f'{m["test"]["dice"]:.4f}' + (f'   (identical copies: {", ".join(record["aliases"])})' if files[1:] else ''))
    print(f'Wrote {len(by_hash)} files to {args.out}')


if __name__ == '__main__':
    main()
