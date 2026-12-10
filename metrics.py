"""IoU, nIoU, Pd, Fa and the Pd-Fa curve. A target is detected when the centroid of a predicted component that is not
matched yet lies within 3 pixels of its centroid. Fa counts the pixels of the unmatched components."""
import cv2
import numpy as np

THRESHOLDS = [k / 255 for k in range(5, 251, 5)]
CURVE_LIMIT = {'IRSTD-1K': 70, 'NUDT-SIRST': 40, 'NUAA-SIRST': 40}     # range of Fa (10^-6) for the mean Pd of the curve


def components(mask):
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return centroids[1:n], stats[1:n, cv2.CC_STAT_AREA]


def match(pred, targets):
    """Number of detected targets and number of false alarm pixels of a binary prediction."""
    centroids, areas = components(pred)
    free = np.ones(len(centroids), bool)
    hits = 0
    for t in targets:
        idx = np.flatnonzero(free)
        close = idx[np.linalg.norm(centroids[idx] - t, axis=1) < 3.0] if len(idx) else idx
        if len(close):
            free[close[0]] = False
            hits += 1
    return hits, int(areas[free].sum())


class Evaluator:
    def __init__(self, threshold=0.5, curve=False):
        self.thresholds = [threshold] + (THRESHOLDS if curve else [])
        self.inter = self.union = self.targets = self.pixels = 0
        self.ratios = []
        self.hits = np.zeros(len(self.thresholds))
        self.false = np.zeros(len(self.thresholds))

    def update(self, prob, gt):
        pred = prob > self.thresholds[0]
        inter, union = int((pred & gt).sum()), int((pred | gt).sum())
        self.inter += inter
        self.union += union
        self.ratios.append(inter / union if union else 1.0)
        targets, _ = components(gt)
        self.targets += len(targets)
        self.pixels += gt.size
        for k, t in enumerate(self.thresholds):
            hits, false = match(prob > t, targets)
            self.hits[k] += hits
            self.false[k] += false

    def result(self):
        """IoU, nIoU and Pd in %, Fa in 10^-6."""
        return dict(IoU=100 * self.inter / max(self.union, 1), nIoU=100 * float(np.mean(self.ratios)),
                    Pd=100 * self.hits[0] / max(self.targets, 1), Fa=1e6 * self.false[0] / max(self.pixels, 1))

    def curve_mean_pd(self, limit):
        """Mean Pd (%) of the Pd-Fa curve for Fa from 0 to limit (10^-6)."""
        pd, fa = 100 * self.hits[1:] / self.targets, 1e6 * self.false[1:] / self.pixels
        order = np.argsort(fa, kind='stable')
        fa, pd = fa[order], np.maximum.accumulate(pd[order])
        x, y = np.r_[0.0, fa], np.r_[0.0, pd]
        return float(np.interp(np.linspace(0, limit, 701), x, y, right=y[-1]).mean())
