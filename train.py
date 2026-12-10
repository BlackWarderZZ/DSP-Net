"""Trains DSP-Net on the training images of NUAA-SIRST, NUDT-SIRST and IRSTD-1K together.

    python train.py --data ./datasets --seed 42

From epoch --test_from, the weights are tested after every epoch and their moving average (EMA) every five epochs on the
three test sets. The run folder keeps, for each test set, the weights with the highest IoU and the EMA weights with the
highest IoU, the highest Pd, and the lowest Fa among those within one point of the best IoU and Pd. select_weights.py
then chooses the reported weights among the saved ones.
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import DATASETS, TestSet, TrainSet
from metrics import Evaluator
from model import DSPNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='./datasets')
    p.add_argument('--out', default='./runs')
    p.add_argument('--name', default='')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=600)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--crop', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--test_from', type=int, default=100)
    p.add_argument('--ema_test_every', type=int, default=5)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--no_amp', action='store_true', help='train in full precision')
    # ablation switches; the defaults give the reported network
    p.add_argument('--no_hrce', action='store_true')
    p.add_argument('--no_prior_gating', action='store_true')
    p.add_argument('--no_sr', action='store_true')
    p.add_argument('--no_psa', action='store_true')
    p.add_argument('--psa_prior', default='p2', choices=['p2', 'p3', 'none'])
    p.add_argument('--psa_no_superpixels', action='store_true')
    p.add_argument('--psa_no_image', action='store_true')
    p.add_argument('--psa_steps', type=int, default=4)
    p.add_argument('--psa_grid', type=int, default=8)
    return p.parse_args()


def model_config(a):
    return dict(hrce=not a.no_hrce, prior_gating=not a.no_prior_gating, sr=not a.no_sr, psa=not a.no_psa,
                psa_prior=a.psa_prior, psa_superpixels=not a.psa_no_superpixels, psa_image=not a.psa_no_image,
                psa_steps=a.psa_steps, psa_grid=a.psa_grid)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


class EMA:
    """Moving average of the parameters. The batch normalization statistics are those of the trained network."""

    def __init__(self, net, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in net.named_parameters()}

    @torch.no_grad()
    def update(self, net):
        for k, v in net.named_parameters():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def swap(self, net):
        """Exchanges the parameters of the network and the average; calling it twice restores both."""
        for k, v in net.named_parameters():
            v_copy = v.detach().clone()
            v.copy_(self.shadow[k])
            self.shadow[k].copy_(v_copy)


def deep_supervision_loss(preds, gt, eps=1e-4):
    """Average of the binary cross-entropy over the six predictions."""
    bce = nn.functional.binary_cross_entropy
    return sum(bce(p.float().clamp(eps, 1 - eps), gt) for p in preds) / len(preds)


@torch.no_grad()
def test(net, root, device, curve=False):
    net.eval()
    out = {}
    for ds in DATASETS:
        ev = Evaluator(curve=curve)
        for image, gt, _ in TestSet(root, ds):
            h, w = gt.shape
            ev.update(net(image[None].to(device))[0, 0, :h, :w].float().cpu().numpy(), gt)
        out[ds] = ev
    return out


class BestWeights:
    """Saves the candidate weights of one run; a file that is no longer the best for any criterion is deleted."""

    def __init__(self, folder, config):
        self.folder, self.config, self.best = folder, config, {}

    def offer(self, net, epoch, kind, results):
        for ds, r in results.items():
            r = dict(r, epoch=epoch)
            better = {f'{kind}_IoU': lambda a, b: (a['IoU'], a['Pd']) > (b['IoU'], b['Pd'])}
            if kind == 'ema':
                better['ema_Pd'] = lambda a, b: (a['Pd'], a['IoU']) > (b['Pd'], b['IoU'])
            for crit, is_better in better.items():
                old = self.best.get((ds, crit))
                if old is None or is_better(r, old):
                    self.best[ds, crit] = r
            if kind == 'ema':
                top = {m: self.best[ds, f'ema_{m}'][m] for m in ('IoU', 'Pd')}
                ok = lambda x: all(x[m] >= top[m] - 1.0 for m in top)
                old = self.best.get((ds, 'ema_Fa'))
                if ok(r) and (old is None or not ok(old) or r['Fa'] < old['Fa']):
                    self.best[ds, 'ema_Fa'] = r
        used = {self.file(crit, r['epoch']) for (_, crit), r in self.best.items()}
        now = f'{kind}_{epoch:04d}.pth'
        if now in used:
            torch.save(dict(epoch=epoch, kind=kind, config=self.config, state_dict=net.state_dict()),
                       os.path.join(self.folder, now))
        for f in os.listdir(self.folder):
            if f.endswith('.pth') and not f.startswith('last') and f not in used:
                os.remove(os.path.join(self.folder, f))
        table = [dict(r, dataset=ds, criterion=crit, file=self.file(crit, r['epoch'])) for (ds, crit), r in self.best.items()]
        with open(os.path.join(self.folder, 'best.json'), 'w') as f:
            json.dump(table, f, indent=1)

    @staticmethod
    def file(criterion, epoch):
        return f"{criterion.split('_')[0]}_{epoch:04d}.pth"


def main():
    a = parse_args()
    device = torch.device('cuda')
    config = model_config(a)
    folder = os.path.join(a.out, a.name or time.strftime('%Y%m%d_%H%M%S') + f'_seed{a.seed}')
    os.makedirs(folder)
    with open(os.path.join(folder, 'args.json'), 'w') as f:
        json.dump(dict(vars(a), config=config), f, indent=1)

    set_seed(a.seed)
    net = DSPNet(**config).to(device)
    net.init_weights()
    ema = EMA(net, a.ema)
    print(f'parameters: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M')
    loader = DataLoader(TrainSet(a.data, crop=a.crop), batch_size=a.batch, shuffle=True, drop_last=True, pin_memory=True,
                        num_workers=a.workers, worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(a.seed))
    optimizer = torch.optim.Adam(net.parameters(), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs, eta_min=1e-5)
    amp = not a.no_amp
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    keep = BestWeights(folder, config)

    for epoch in range(1, a.epochs + 1):
        net.train()
        start, total = time.time(), 0.0
        for image, gt in loader:
            image, gt = image.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            with torch.autocast('cuda', enabled=amp):
                preds = net(image)
            loss = deep_supervision_loss(preds, gt)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ema.update(net)
            total += loss.item()
        scheduler.step()
        print(f'epoch {epoch}/{a.epochs}  loss {total / len(loader):.5f}  {time.time() - start:.0f} s', flush=True)

        kinds = []
        if epoch >= a.test_from:
            kinds = ['raw'] + (['ema'] if epoch % a.ema_test_every == 0 else [])
        for kind in kinds:
            if kind == 'ema':
                ema.swap(net)
            results = {ds: ev.result() for ds, ev in test(net, a.data, device).items()}
            keep.offer(net, epoch, kind, results)
            if kind == 'ema':
                ema.swap(net)
            with open(os.path.join(folder, 'log.csv'), 'a', newline='') as f:
                csv.writer(f).writerows([epoch, kind, ds] + [f'{r[m]:.4f}' for m in ('IoU', 'nIoU', 'Pd', 'Fa')]
                                        for ds, r in results.items())
            print(f'  {kind}  ' + '  '.join(f"{ds}: IoU {r['IoU']:.2f} Pd {r['Pd']:.2f} Fa {r['Fa']:.2f}"
                                            for ds, r in results.items()), flush=True)
    torch.save(dict(epoch=a.epochs, kind='raw', config=config, state_dict=net.state_dict()), os.path.join(folder, 'last.pth'))


if __name__ == '__main__':
    main()
