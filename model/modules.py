"""Modules of DSP-Net: prior-gated high-resolution context exchange (PG-HRCE), skip refinement (SR), and
prior-propagating superpixel aggregation (PSA). The symbols in the comments are those of the paper."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .sctransnet import ResBlock


def resize(x, size):
    return x if x.shape[-2:] == size else F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class UpProject(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x, size):
        return self.bn(self.proj(F.interpolate(x, size=size, mode='bilinear', align_corners=True)))


class PGHRCE(nn.Module):
    """Exchanges information between X3 (1/4 resolution) and X4 (1/8 resolution) under the coarsest prior P5.

    H0  = R(X3)
    X4' = X4 + alpha * Down(H0) * (1 + lambda * P5)
    U   = Up(X4')
    G   = sigmoid(Wg[H0, U] + bg + kappa * P5)
    H1  = R(H0 + beta * G * U)
    X3' = X3 + gamma * H1

    lambda and kappa start at zero, so the module starts as an exchange without the prior. With prior=False it is the
    plain exchange (HRCE) of the ablation study.
    """

    def __init__(self, c3, c4, prior=True, init=0.1):
        super().__init__()
        self.refine = ResBlock(c3, c3)                         # R, shared by the two refinements
        self.gamma = nn.Parameter(torch.tensor(float(init)))
        self.down = ConvBNAct(c3, c4, stride=2)
        self.up = UpProject(c4, c3)
        self.alpha = nn.Parameter(torch.tensor(float(init)))
        self.beta = nn.Parameter(torch.tensor(float(init)))
        self.gate = nn.Conv2d(c3 * 2, c3, kernel_size=1)
        self.prior = prior
        if prior:
            self.lam = nn.Parameter(torch.zeros(1))
            self.kappa = nn.Parameter(torch.zeros(1, c3, 1, 1))

    def forward(self, x3, x4, p5=None):
        h0 = self.refine(x3)
        inject = self.alpha * self.down(h0)
        if self.prior:
            inject = inject * (1 + self.lam * resize(p5, x4.shape[-2:]))
        x4 = x4 + inject
        u = self.up(x4, h0.shape[-2:])
        # Wg[H0, U] + bg, one half of the weights at a time, which avoids the concatenated feature
        w_h, w_u = self.gate.weight.chunk(2, dim=1)
        logits = F.conv2d(h0, w_h, bias=self.gate.bias) + F.conv2d(u, w_u)
        if self.prior:
            logits = logits + self.kappa * resize(p5, h0.shape[-2:])
        h1 = self.refine(h0 + self.beta * (torch.sigmoid(logits) * u))
        return x3 + self.gamma * h1, x4


class SkipRefinement(nn.Module):
    """S' = ReLU(BN(W S))."""

    def __init__(self, channels):
        super().__init__()
        self.fuse = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())

    def forward(self, x):
        return self.fuse(x)


class PSA(nn.Module):
    """Groups the pixels of the full-resolution decoder feature D1 into superpixels and propagates the prior P2 within them.

    E   = BN(We[D1, I])
    q   = soft assignment of each pixel to the superpixels of the 3 x 3 cells around its own cell (soft k-means on E)
    A   = average within each superpixel, read back to the pixels
    D1' = D1 + BN(Wo[A(D1), A(D1) * A^K(P2), A(P2), A^K(P2)])

    Distances and sums are computed in single precision. The parts without batch normalization are recomputed in the
    backward pass to save memory.

    grid: cell size g in pixels; steps: propagation steps K; iters: assignment iterations.
    use_superpixels=False and use_image=False are the variants of the ablation study.
    """

    def __init__(self, channels, emb=16, grid=8, iters=3, steps=4, use_superpixels=True, use_image=True):
        super().__init__()
        self.grid, self.iters, self.steps = grid, iters, steps
        self.use_superpixels, self.use_image = use_superpixels, use_image
        self.embed = nn.Sequential(nn.Conv2d(channels + int(use_image), emb, 1), nn.BatchNorm2d(emb))
        self.temp = nn.Parameter(torch.tensor(0.1))            # tau
        self.out = nn.Sequential(nn.Conv2d(2 * channels + 2, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))

    @staticmethod
    def _neighbors(s):
        """(B, C, h, w) -> (B, C, 9, h, w): the values of the 3 x 3 cells around each cell, zero outside the grid."""
        b, c, h, w = s.shape
        return F.unfold(s, 3, padding=1).view(b, c, 9, h, w)

    def _to_superpixels(self, q, v):
        """Averages of v (B, C, H, W) within the superpixels under the assignment q (B, 9, H, W)."""
        b, c, H, W = v.shape
        g, h, w = self.grid, H // self.grid, W // self.grid
        q = q.reshape(b, 9, h, g, w, g)
        num = torch.einsum('bkhiwj,bchiwj->bckhw', q, v.reshape(b, c, h, g, w, g))
        den = q.sum((3, 5))
        num = F.fold(num.reshape(b, c * 9, h * w), (h, w), 3, padding=1)
        den = F.fold(den.reshape(b, 9, h * w), (h, w), 3, padding=1)
        return num / (den + 1e-6)

    def _to_pixels(self, q, s):
        b, c, h, w = s.shape
        g = self.grid
        out = torch.einsum('bkhiwj,bckhw->bchiwj', q.reshape(b, 9, h, g, w, g), self._neighbors(s))
        return out.reshape(b, c, h * g, w * g)

    def assign(self, f):
        b, e, H, W = f.shape
        g, h, w = self.grid, H // self.grid, W // self.grid
        inside = self._neighbors(f.new_ones(b, 1, h, w)).view(b, 9, h, w)
        outside = inside.repeat_interleave(g, dim=-2).repeat_interleave(g, dim=-1) < 0.5
        pixels = f.reshape(b, e, 1, h, g, w, g)
        centers = F.avg_pool2d(f, g)
        q = None
        for _ in range(self.iters):
            dist = ((pixels - self._neighbors(centers)[:, :, :, :, None, :, None]) ** 2).sum(1).view(b, 9, H, W)
            q = torch.softmax((-self.temp.abs() * dist).masked_fill(outside, float('-inf')), dim=1)
            centers = self._to_superpixels(q, f)
        return q

    def aggregate(self, q, v, steps):
        for _ in range(steps):
            v = self._to_pixels(q, self._to_superpixels(q, v))
        return v

    @staticmethod
    def _run(fn, *inputs):
        if any(torch.is_tensor(t) and t.requires_grad for t in inputs):
            return checkpoint(fn, *inputs, use_reentrant=False)
        return fn(*inputs)

    def forward(self, d1, image, p2):
        H, W = d1.shape[-2:]
        if H % self.grid or W % self.grid:
            raise ValueError('PSA needs an input whose height and width are divisible by the cell size')
        with torch.autocast(device_type=d1.device.type, enabled=False):
            d, image, p = d1.float(), image.float(), p2.float()
            if not self.use_superpixels:
                y = self.out(torch.cat([d, d * p, p, p], 1))
                return d1 + y.to(d1.dtype)
            f = self.embed(torch.cat([d, image], 1) if self.use_image else d)
            q = self._run(self.assign, f)
            first = self._run(self.aggregate, q, torch.cat([d, p], 1), 1)
            r, q1 = first[:, :-1], first[:, -1:]
            qk = self._run(self.aggregate, q, q1, self.steps - 1)
            y = self.out(torch.cat([r, r * qk, q1, qk], 1))
        return d1 + y.to(d1.dtype)
