"""Build the report tables from existing outputs only (never trains, never estimates).

Sources, all under results/:
  eval/*.json  from evaluate_checkpoints.py (re-evaluated checkpoints, with confusion counts)
  *.json       from train.py (its 'metrics_native' block uses the same protocol)
If both exist for the same run name, the re-evaluation is used. Point-supervised runs are ignored.

Writes
  results/summary.csv      one row per dataset x model x loss x augmentation x run set x split
  results/per_run.csv      every individual run (per-seed values, e.g. run-to-run Dice noise)
  results/tables.tex       Table 1 (models x datasets x splits) and Table 2 (loss/augmentation ablation, test)
  results/needs_rerun.md   every cell left as -- or with fewer than 3 runs
  results/diagnostics.md   DRIVE resolution/FOV variants and the PH2 threshold sweep (if evaluated with
                           --diagnose / --sweep)

    python make_tables.py
    python make_tables.py --merge-bce-repeats   # pool the 'pilot' BCE run with the unseeded ablation BCE run
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from measure import METRICS, metrics

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
SPLITS = ['train', 'val', 'test']
STD_DDOF = 0  # population std, same as summarize.py and the Part 2 tables; set to 1 for sample std
TARGET_SEEDS = 3
NAMES = {'dice': 'Dice', 'iou': 'IoU', 'accuracy': 'Acc.', 'sensitivity': 'Sens.', 'specificity': 'Spec.',
         'precision': 'Prec.'}
DS_NAME = {'ph2': 'PH2', 'drive': 'DRIVE'}
MODEL_NAME = {'EncDec': 'Encoder-decoder', 'UNet': 'U-Net'}
LOSS_NAME = {'bce': 'BCE', 'focal': 'Focal', 'wbce': 'Weighted BCE'}
SET_NAME = {'seeded': 'seeded runs', 'unseeded': 'ablation run', 'pilot': 'pilot run = report BCE_baseline',
            'unseeded+pilot': 'ablation + pilot run'}
UNET_SIZE = {'ph2': 256, 'drive': 512}
# Values currently in the report (for the old -> new comparison and the DRIVE discrepancy check)
REPORT_T1_DRIVE_UNET = {'dice': 0.659, 'accuracy': 0.945, 'sensitivity': 0.606, 'specificity': 0.977}
REPORT_T2_DRIVE_BCE_BASELINE = {'dice': 0.653, 'accuracy': 0.919, 'sensitivity': 0.597, 'specificity': 0.966}

# Table 1: (dataset, model, size); Table 2: (dataset, loss, augment, run_set) expected even when missing
TABLE1 = [('ph2', 'EncDec', 128), ('ph2', 'UNet', 256), ('drive', 'EncDec', 128), ('drive', 'UNet', 512)]
TABLE2 = [('ph2', 'bce', False, 'unseeded'), ('ph2', 'bce', False, 'pilot'), ('ph2', 'focal', False, 'unseeded'),
          ('ph2', 'wbce', False, 'unseeded'),
          ('drive', 'bce', False, 'unseeded'), ('drive', 'bce', False, 'pilot'), ('drive', 'bce', True, 'unseeded'),
          ('drive', 'focal', True, 'unseeded'), ('drive', 'wbce', True, 'unseeded')]


def load_runs():
    runs = {}
    for f in sorted(RES.glob('*.json')):  # train.py outputs
        r = json.loads(f.read_text())
        if r.get('weak') or not r.get('metrics_native') or r['args']['dataset'] not in DS_NAME:
            continue
        a = r['args']
        cfg = {'model': r['model'], 'dataset': a['dataset'], 'size': a['size'], 'loss': a['loss'],
               'augment': a['augment'], 'epochs': a['epochs'], 'batch_size': a['batch_size'], 'lr': a['lr'],
               'seed': a.get('seed'), 'run_set': 'seeded' if 'seed' in a else 'unseeded'}
        runs[f.stem] = {'name': f.stem, 'cfg': cfg, 'metrics': r['metrics_native'], 'counts': None,
                        'source': f'results/{f.name} (train.py)', 'aliases': []}
    for f in sorted((RES / 'eval').glob('*.json')):  # re-evaluations take precedence
        r = json.loads(f.read_text())
        runs[f.stem] = {'name': f.stem, 'cfg': r['config'], 'metrics': r['metrics_native'], 'counts': r['counts'],
                        'source': f'results/eval/{f.name} (re-evaluated {r["checkpoint"]})',
                        'aliases': r.get('aliases', [])}
    return list(runs.values())


def group_key(cfg, merge):
    rs = cfg['run_set']
    if merge and cfg['loss'] == 'bce' and not cfg['augment'] and cfg['model'] == 'UNet' and rs in ('unseeded', 'pilot'):
        return (cfg['dataset'], cfg['model'], cfg['size'], cfg['loss'], cfg['augment'], 'unseeded+pilot', None, None, None)
    # pilot runs have no recorded epochs/bs/lr, so they never share a group with a recorded config
    return (cfg['dataset'], cfg['model'], cfg['size'], cfg['loss'], cfg['augment'], rs,
            cfg['epochs'], cfg['batch_size'], cfg['lr'])


def stats(runs, split):
    vals = {m: np.array([r['metrics'][split][m] for r in runs]) for m in METRICS}
    n = len(runs)
    return {m: (v.mean(), v.std(ddof=STD_DDOF) if n > STD_DDOF else float('nan')) for m, v in vals.items()}, n


def fmt(mean, std, n, tex):
    if n == 0:
        return '--'
    if n == 1 or np.isnan(std):
        return f'{mean:.3f}'
    return f'{mean:.3f}$\\pm${std:.3f}' if tex else f'{mean:.3f} ± {std:.3f}'


def pick(groups, dataset, model, size, loss='bce', augment=False, run_set=None):
    """The group for one table cell. Without run_set (Table 1): seeded runs if they exist, else the
    pilot run (the run the original report's Table 1 used), else the unseeded ablation run."""
    cands = {k: v for k, v in groups.items() if k[:5] == (dataset, model, size, loss, augment)}
    order = [run_set] if run_set else ['seeded', 'unseeded+pilot', 'pilot', 'unseeded']
    for rs in order:
        hits = [(k, v) for k, v in cands.items() if k[5] == rs]
        if hits:
            return max(hits, key=lambda kv: len(kv[1]))
    return None, []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--merge-bce-repeats', action='store_true')
    args = parser.parse_args()
    RES.mkdir(exist_ok=True)

    runs = load_runs()
    groups = defaultdict(list)
    for r in runs:
        groups[group_key(r['cfg'], args.merge_bce_repeats)].append(r)
    print(f'{len(runs)} runs in {len(groups)} configurations')
    needs = []

    # ---------- per_run.csv ----------
    with open(RES / 'per_run.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'dataset', 'model', 'size', 'loss', 'augment', 'run_set', 'epochs', 'batch_size', 'lr',
                    'seed', 'split'] + METRICS + ['source', 'aliases'])
        for r in sorted(runs, key=lambda r: group_key(r['cfg'], False)[:6] + (str(r['cfg']['seed']),)):
            c = r['cfg']
            for s in SPLITS:
                w.writerow([r['name'], c['dataset'], c['model'], c['size'], c['loss'], c['augment'], c['run_set'],
                            c['epochs'], c['batch_size'], c['lr'], c['seed'], s] +
                           [f'{r["metrics"][s][m]:.4f}' for m in METRICS] + [r['source'], ';'.join(r['aliases'])])

    # ---------- summary.csv ----------
    rows = []
    seen = set()
    for k, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        seen.add(k[:6])
        for s in SPLITS:
            st, n = stats(rs, s)
            rows.append(list(k) + [s, n, ';'.join('' if r['cfg']['seed'] is None else str(r['cfg']['seed']) for r in rs)] +
                        sum([[f'{st[m][0]:.4f}', '--' if n == 1 else f'{st[m][1]:.4f}'] for m in METRICS], []) +
                        [';'.join(f'{r["metrics"][s]["dice"]:.4f}' for r in rs), ';'.join(r['name'] for r in rs)])
    # expected configurations with no data at all
    expected = [(d, m, sz, 'bce', False, 'seeded') for d, m, sz in TABLE1] + \
               [(d, 'UNet', UNET_SIZE[d], l, a, rs) for d, l, a, rs in TABLE2]
    for e in expected:
        if e[5] == 'seeded':  # Table 1 falls back to other run sets, so it is only missing if nothing exists
            missing = not any(k[:5] == e[:5] for k in seen)
        elif args.merge_bce_repeats and e[3] == 'bce' and not e[4]:
            missing = (*e[:5], 'unseeded+pilot') not in seen
        else:
            missing = e not in seen
        if missing:
            for s in SPLITS:
                rows.append(list(e) + ['', '', '', s, 0, ''] + ['--'] * (2 * len(METRICS)) + ['--', ''])
    with open(RES / 'summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'model', 'size', 'loss', 'augment', 'run_set', 'epochs', 'batch_size', 'lr', 'split',
                    'n_seeds', 'seeds'] + sum([[f'{m}_mean', f'{m}_std'] for m in METRICS], []) +
                   ['dice_per_run', 'runs'])
        w.writerows(rows)

    # ---------- Table 1 ----------
    t1 = ['% Table 1: models x datasets x splits. Generated by make_tables.py -- do not edit by hand.',
          '\\begin{table*}[t]', '\\centering\\small', '\\begin{tabular}{lllc' + 'c' * len(METRICS) + '}',
          '\\toprule', 'Dataset & Model (input) & Split & $n$ & ' + ' & '.join(NAMES[m] for m in METRICS) + ' \\\\',
          '\\midrule']
    for i, (d, model, size) in enumerate(TABLE1):
        k, rs = pick(groups, d, model, size)
        if not rs:
            needs.append(f'Table 1, {DS_NAME[d]} {MODEL_NAME[model]} ({size}x{size}, BCE): no checkpoint or result '
                         f'file. Copy its results/*.json from the HPC if extra.sh ran, otherwise train '
                         f'{TARGET_SEEDS} seeds.')
        elif len(rs) < TARGET_SEEDS:
            needs.append(f'Table 1, {DS_NAME[d]} {MODEL_NAME[model]}: only n={len(rs)} run(s) ({SET_NAME[k[5]]}); '
                         f'{TARGET_SEEDS - len(rs)} more seed(s) needed for mean ± std over {TARGET_SEEDS} seeds.')
        for j, s in enumerate(SPLITS):
            st, n = stats(rs, s) if rs else ({m: (0, 0) for m in METRICS}, 0)
            lead = f'{DS_NAME[d]} & {MODEL_NAME[model]} (${size}^2$)' if j == 0 else ' & '
            t1.append(f'{lead} & {s} & {n if n else "--"} & ' +
                      ' & '.join(fmt(*st[m], n, True) for m in METRICS) + ' \\\\')
        if i < len(TABLE1) - 1:
            t1.append('\\midrule' if TABLE1[i + 1][0] != d else '\\cmidrule(l){2-' + str(4 + len(METRICS)) + '}')
    t1 += ['\\bottomrule', '\\end{tabular}',
           '\\caption{Segmentation results with BCE loss, no augmentation, at native resolution (predicted logits '
           'upsampled bilinearly), threshold $p=0.5$, confusion matrix pooled over each split; DRIVE pixels inside '
           'the FOV mask only. Mean$\\pm$std over $n$ runs (a single value when $n=1$). '
           'Splits: PH2 140/30/30, DRIVE 12/4/4 (from the 20 labelled training images).}',
           '\\label{tab:models}', '\\end{table*}']

    # ---------- Table 2 ----------
    t2 = ['% Table 2: loss / augmentation ablation, test split. Generated by make_tables.py -- do not edit by hand.',
          '\\begin{table*}[t]', '\\centering\\small', '\\begin{tabular}{lllc' + 'c' * len(METRICS) + '}',
          '\\toprule', 'Dataset & Loss & Aug. & $n$ & ' + ' & '.join(NAMES[m] for m in METRICS) + ' \\\\',
          '\\midrule']
    rows2 = []
    for d, loss, aug, rs_name in TABLE2:
        if args.merge_bce_repeats and loss == 'bce' and not aug:
            if rs_name == 'pilot':
                continue
            rs_name = 'unseeded+pilot'
        rows2.append((d, loss, aug, rs_name))
    for k in groups:  # seeded 3-seed runs of an ablation configuration get their own row
        if k[1] == 'UNet' and k[2] == UNET_SIZE.get(k[0]) and k[5] == 'seeded':
            rows2.append((k[0], k[3], k[4], 'seeded'))
    rows2 = sorted(set(rows2), key=lambda r: (r[0] != 'ph2', r[2], ['bce', 'focal', 'wbce'].index(r[1]),
                                              ['seeded', 'unseeded', 'unseeded+pilot', 'pilot'].index(r[3])))
    for i, (d, loss, aug, rs_name) in enumerate(rows2):
        k, rs = pick(groups, d, 'UNet', UNET_SIZE[d], loss, aug, rs_name)
        label = LOSS_NAME[loss] + {'pilot': ' baseline', 'seeded': ' (seeds)', 'unseeded+pilot': ' (2 runs)'}.get(rs_name, '')
        if not rs:
            needs.append(f'Table 2, {DS_NAME[d]} {label}{" + aug" if aug else ""}: no checkpoint or result file.')
        elif len(rs) < TARGET_SEEDS:
            needs.append(f'Table 2, {DS_NAME[d]} {label}{" + aug" if aug else ""}: only n={len(rs)} run(s); '
                         f'{TARGET_SEEDS - len(rs)} more seed(s) needed for mean ± std over {TARGET_SEEDS} seeds.')
        st, n = stats(rs, 'test') if rs else ({m: (0, 0) for m in METRICS}, 0)
        t2.append(f'{DS_NAME[d]} & {label} & {"yes" if aug else "no"} & {n if n else "--"} & ' +
                  ' & '.join(fmt(*st[m], n, True) for m in METRICS) + ' \\\\')
        if i < len(rows2) - 1 and rows2[i + 1][0] != d:
            t2.append('\\midrule')
    t2 += ['\\bottomrule', '\\end{tabular}',
           '\\caption{Loss and augmentation ablation, U-Net (PH2 $256^2$, DRIVE $512^2$), test split, same protocol '
           'as Table~\\ref{tab:models}. Model after the last epoch, threshold $p=0.5$. Mean$\\pm$std over $n$ runs '
           '(a single value when $n=1$).}', '\\label{tab:ablation}', '\\end{table*}']
    (RES / 'tables.tex').write_text('\n'.join(t1) + '\n\n' + '\n'.join(t2) + '\n')

    # ---------- diagnostics ----------
    diag = ['# Diagnostics (from re-evaluated checkpoints)', '']
    drive_bce = [r for r in runs if r['counts'] and r['cfg']['dataset'] == 'drive' and r['cfg']['model'] == 'UNet'
                 and r['cfg']['loss'] == 'bce' and not r['cfg']['augment'] and 'model_whole' in r['counts']['test']]
    if drive_bce:
        diag += ['## DRIVE U-Net BCE: which evaluation reproduces which report number', '',
                 f'Report Table 1: {REPORT_T1_DRIVE_UNET}', f'Report Table 2 "BCE_baseline": {REPORT_T2_DRIVE_BCE_BASELINE}', '',
                 '| run | split | mode | Dice | Acc. | Sens. | Spec. | matches |', '|---|---|---|---|---|---|---|---|']
        for r in drive_bce:
            for s in ['val', 'test']:
                for mode, c in r['counts'][s].items():
                    m = metrics(torch.tensor(c['0.5'], dtype=torch.double)[:, None])
                    hit = [name for name, ref in [('Table 1', REPORT_T1_DRIVE_UNET), ('Table 2', REPORT_T2_DRIVE_BCE_BASELINE)]
                           if all(abs(round(m[k], 3) - v) < 1e-9 for k, v in ref.items())]
                    diag.append(f'| {r["name"]} | {s} | {mode} | {m["dice"]:.3f} | {m["accuracy"]:.3f} | '
                                f'{m["sensitivity"]:.3f} | {m["specificity"]:.3f} | {", ".join(hit)} |')
        diag.append('')
    swept = [r for r in runs if r['counts'] and len(r['counts']['val']['native_fov']) > 1]
    if swept:
        diag += ['## Threshold sweep (native resolution, FOV for DRIVE). Not used in the tables (they use p = 0.5)', '',
                 '| run | val-optimal p | val Dice @0.5 | val Dice @opt | test Dice @0.5 | test Dice @val-opt |',
                 '|---|---|---|---|---|---|']
        for r in swept:
            dice = {s: {float(t): metrics(torch.tensor(c, dtype=torch.double)[:, None])['dice']
                        for t, c in r['counts'][s]['native_fov'].items()} for s in ['val', 'test']}
            best = max(dice['val'], key=dice['val'].get)
            diag.append(f'| {r["name"]} | {best:.2f} | {dice["val"][0.5]:.3f} | {dice["val"][best]:.3f} | '
                        f'{dice["test"][0.5]:.3f} | {dice["test"][best]:.3f} |')
    if len(diag) == 2:
        diag.append('No diagnostic data: run  python evaluate_checkpoints.py --diagnose --sweep')
    (RES / 'diagnostics.md').write_text('\n'.join(diag) + '\n')

    (RES / 'needs_rerun.md').write_text('# Needs rerun / missing\n\n' + '\n'.join(f'- {n}' for n in needs) + '\n')

    # ---------- console ----------
    print('\nPer-run Dice (val / test), grouped by configuration:')
    for k, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        print(f'  {k[0]:5s} {k[1]:6s} {k[2]:3d} {k[3]:5s} aug={str(k[4]):5s} {k[5]:15s} n={len(rs)}: ' +
              ', '.join(f'{r["metrics"]["val"]["dice"]:.3f}/{r["metrics"]["test"]["dice"]:.3f}' for r in rs))
    print('\nNeeds rerun:' if needs else '\nNothing missing.')
    for n in needs:
        print(f'  - {n}')
    print(f'\nWrote {", ".join(p.name for p in [RES / "summary.csv", RES / "per_run.csv", RES / "tables.tex", RES / "needs_rerun.md", RES / "diagnostics.md"])} to {RES}')


if __name__ == '__main__':
    main()
