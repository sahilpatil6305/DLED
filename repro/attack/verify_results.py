#!/usr/bin/env python3
"""Check the paper's headline attack numbers against per-sample results (CPU, standard library only).

    python repro/attack/verify_results.py --runs <folder with the ten *_final_{margin,ce} run folders>

Reads per_sample.csv of the ten final runs (5 models x margin/ce), computes the OFFICIAL attack success
(worst case over the two losses, separately at each budget) for E1, E2, E3R, E4 at 1/255 and 4/255, and
compares it with the values in the paper (EXPECTED below, copied from the paired-comparison output
of 15 Nov 2026).  Also checks that all ten runs attacked the same images.

  default  --tol 0.05   the released result files must reproduce the table exactly (values are k/300)
  your own re-run       use e.g. --tol 6   (95% intervals are about +-6 points at n=300; a retrained
                        baseline and different GPUs shift decisions, so only statistical agreement is expected)
Exit code 0 = all cells within tolerance, 1 = at least one cell outside, 2 = input problem.
"""
import argparse
import csv
import glob
import os
import sys

MODELS = ['baseline', 'ft_clean', 'at_pgd', 'at_evat', 'at_reject']
# {(attack, eps): [baseline, ft_clean, at_pgd, at_evat, at_reject]}  official success %, worst case over losses
EXPECTED = {
    ('E1', 1.0): [64.7, 53.0, 58.0, 62.3, 45.3], ('E1', 4.0): [98.3, 97.0, 93.3, 90.0, 86.0],
    ('E2', 1.0): [100.0, 100.0, 92.7, 100.0, 98.3], ('E2', 4.0): [100.0, 100.0, 99.0, 100.0, 99.7],
    ('E3R', 1.0): [98.0, 98.0, 99.0, 91.0, 91.0], ('E3R', 4.0): [100.0, 100.0, 100.0, 92.0, 96.0],
    ('E4', 1.0): [69.3, 64.3, 59.3, 59.3, 55.3], ('E4', 4.0): [99.3, 99.0, 85.0, 75.7, 85.7],
}
N_CELL = {'E1': 300, 'E2': 300, 'E3R': 100, 'E4': 300}

ap = argparse.ArgumentParser()
ap.add_argument('--runs', required=True)
ap.add_argument('--tol', type=float, default=0.05, help='allowed absolute difference in percentage points')
args = ap.parse_args()


def load(model, loss):
    hits = sorted(glob.glob(os.path.join(os.path.expanduser(args.runs), f'*_{model}_final_{loss}', 'per_sample.csv')))
    if not hits:
        sys.exit(f'missing run folder *_{model}_final_{loss} under {args.runs}')
    d, meta = {}, {}
    for r in csv.DictReader(open(hits[-1])):
        k = (r['attack'], float(r['eps']), int(r['idx']))
        d[k] = int(float(r['success_official']))
        meta[k] = (r['label'], r['method'])
    return d, meta


data, meta0 = {}, None
for m in MODELS:
    for loss in ('margin', 'ce'):
        d, meta = load(m, loss)
        data[(m, loss)] = d
        if meta0 is None:
            meta0 = meta
        elif meta != meta0:
            sys.exit(f'PAIRING FAILED: {m}/{loss} attacked different images or labels than {MODELS[0]}/margin')
print(f'pairing check: {len(meta0)} (attack, eps, image) cells, labels and methods identical across all 10 runs')

bad, worst_dev, n_checked = 0, 0.0, 0
print(f'\n{"cell":10s} ' + ' '.join(f'{m:>10s}' for m in MODELS) + '   (computed / expected)')
for (a, e), exp in EXPECTED.items():
    keys = sorted(k for k in meta0 if k[0] == a and k[1] == e)
    if len(keys) != N_CELL[a]:
        sys.exit(f'{a}@{e:g}: {len(keys)} images, expected {N_CELL[a]}')
    row = []
    for m, ex in zip(MODELS, exp):
        got = 100.0 * sum(max(data[(m, 'margin')][k], data[(m, 'ce')][k]) for k in keys) / len(keys)
        dev = abs(got - ex)
        worst_dev = max(worst_dev, dev)
        n_checked += 1
        flag = '' if dev <= args.tol else '!'
        bad += dev > args.tol
        row.append(f'{got:5.1f}/{ex:5.1f}{flag}')
    print(f'{a + "@" + format(e, "g"):10s} ' + ' '.join(f'{c:>10s}' for c in row))

print(f'\n{n_checked} cells checked, largest deviation {worst_dev:.2f} points, tolerance {args.tol}')
print('PASS' if not bad else f'FAIL: {bad} cell(s) outside tolerance (marked !)')
sys.exit(0 if not bad else 1)
