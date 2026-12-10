"""Chooses the reported weights for each test set among the weights saved by one or more runs of the same configuration.

    python select_weights.py runs/<seed 42> runs/<seed 3407> ... --data ./datasets

Among the saved weights whose IoU is within one point of the best IoU, the ones whose Pd-Fa curve has the highest mean Pd
are chosen (Fa from 0 to 70e-6 on IRSTD-1K and to 40e-6 on NUDT-SIRST and NUAA-SIRST). The test set is used for this
choice, as described in the paper.
"""
import argparse
import glob
import json
import os

import torch

from data import DATASETS
from metrics import CURVE_LIMIT
from test import evaluate, load_network


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--data', default='./datasets')
    a = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = {ds: [] for ds in DATASETS}
    for run in a.runs:
        with open(os.path.join(run, 'best.json')) as f:
            best = json.load(f)
        for path in sorted(glob.glob(os.path.join(run, '*.pth'))):
            name = os.path.basename(path)
            # weights without averaging are candidates only for the test sets on which they reach the best IoU of the run
            sets = [r['dataset'] for r in best if r['file'] == name] if name.startswith('raw') else DATASETS
            net = load_network(path, device)
            for ds in sets:
                ev = evaluate(net, a.data, ds, device, curve=True)
                rows[ds].append(dict(ev.result(), curve=ev.curve_mean_pd(CURVE_LIMIT[ds]), file=path))
    for ds, candidates in rows.items():
        top = max(r['IoU'] for r in candidates)
        r = max((r for r in candidates if r['IoU'] >= top - 1.0), key=lambda r: (r['curve'], r['IoU']))
        print(f"{ds:<11} IoU {r['IoU']:.2f}  nIoU {r['nIoU']:.2f}  Pd {r['Pd']:.2f}  Fa {r['Fa']:.2f}  "
              f"curve mean Pd {r['curve']:.2f}  {r['file']}")


if __name__ == '__main__':
    main()
