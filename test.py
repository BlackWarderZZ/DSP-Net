"""Tests saved weights on one or all test sets and optionally saves the predictions.

    python test.py --weights runs/<run>/<file>.pth --data ./datasets [--dataset IRSTD-1K] [--save predictions]
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

from data import DATASETS, TestSet
from metrics import CURVE_LIMIT, Evaluator
from model import DSPNet


def load_network(path, device):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    net = DSPNet(**ckpt['config'])
    net.load_state_dict(ckpt['state_dict'])
    return net.to(device).eval()


@torch.no_grad()
def evaluate(net, root, dataset, device, threshold=0.5, curve=False, save=None):
    ev = Evaluator(threshold, curve)
    for image, gt, name in TestSet(root, dataset):
        h, w = gt.shape
        prob = net(image[None].to(device))[0, 0, :h, :w].float().cpu().numpy()
        ev.update(prob, gt)
        if save:
            os.makedirs(os.path.join(save, dataset), exist_ok=True)
            Image.fromarray(np.uint8(prob * 255 + 0.5)).save(os.path.join(save, dataset, name + '.png'))
    return ev


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', required=True)
    p.add_argument('--data', default='./datasets')
    p.add_argument('--dataset', default='all', choices=('all',) + DATASETS)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--curve', action='store_true', help='also report the mean Pd of the Pd-Fa curve')
    p.add_argument('--save', default=None, help='folder for the probability maps')
    a = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = load_network(a.weights, device)
    for ds in DATASETS if a.dataset == 'all' else (a.dataset,):
        ev = evaluate(net, a.data, ds, device, a.threshold, a.curve, a.save)
        r = ev.result()
        line = f"{ds:<11} IoU {r['IoU']:.2f}  nIoU {r['nIoU']:.2f}  Pd {r['Pd']:.2f}  Fa {r['Fa']:.2f}"
        print(line + (f'  curve mean Pd {ev.curve_mean_pd(CURVE_LIMIT[ds]):.2f}' if a.curve else ''))


if __name__ == '__main__':
    main()
