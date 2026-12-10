"""DSP-Net: the deep supervision predictions of a U-shaped network are reused as target priors."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import PGHRCE, PSA, SkipRefinement, resize
from .sctransnet import ChannelTransformer, ResBlock, UpBlock


class DSPNet(nn.Module):
    """In training mode, returns the six supervised predictions (P5, P4, P3, P2, P0, P1) at the input resolution.
    In evaluation mode, returns only the final prediction P1.

    The default arguments give the reported network. The switches give the rows of the ablation tables:
        hrce, prior_gating, sr, psa     baseline and the modules added in turn
        psa_prior                       'p2' (reported), 'p3' (prior at 1/4 scale) or 'none'
        psa_superpixels, psa_image      PSA without superpixels or without the image
        psa_steps, psa_grid             propagation steps K and cell size
    The height and width of the input must be divisible by 32.
    """

    def __init__(self, in_channels=1, base=32, hrce=True, prior_gating=True, sr=True, psa=True, psa_prior='p2',
                 psa_superpixels=True, psa_image=True, psa_steps=4, psa_grid=8, psa_iters=3):
        super().__init__()
        if psa_prior not in ('p2', 'p3', 'none'):
            raise ValueError(f'unknown psa_prior: {psa_prior}')
        c = (base, base * 2, base * 4, base * 8)
        self.psa_prior = psa_prior
        self.pool = nn.MaxPool2d(2, 2)
        self.enc1 = ResBlock(in_channels, c[0])
        self.enc2 = ResBlock(c[0], c[1])
        self.enc3 = ResBlock(c[1], c[2])
        self.enc4 = ResBlock(c[2], c[3])
        self.enc5 = ResBlock(c[3], c[3])
        self.pg_hrce = PGHRCE(c[2], c[3], prior=prior_gating) if hrce else None
        self.transformer = ChannelTransformer(c)
        self.dec4 = UpBlock(c[3] * 2, c[2])
        self.dec3 = UpBlock(c[2] * 2, c[1])
        self.dec2 = UpBlock(c[1] * 2, c[0])
        self.dec1 = UpBlock(c[0] * 2, c[0])
        self.head1 = nn.Conv2d(c[0], 1, 1)
        self.head5 = nn.Conv2d(c[3], 1, 1)                     # deep supervision heads h_s
        self.head4 = nn.Conv2d(c[2], 1, 1)
        self.head3 = nn.Conv2d(c[1], 1, 1)
        self.head2 = nn.Conv2d(c[0], 1, 1)
        self.fuse = nn.Conv2d(5, 1, 1)                         # P0
        # Built with a forked random state: the other layers start from the same weights with and without SR and PSA.
        with torch.random.fork_rng(devices=[]):
            self.sr = nn.ModuleList(SkipRefinement(ch) for ch in c) if sr else None
            self.psa = PSA(c[0], grid=psa_grid, iters=psa_iters, steps=psa_steps, use_superpixels=psa_superpixels,
                           use_image=psa_image) if psa else None

    def init_weights(self):
        """Kaiming initialization of the convolutions and linear layers, N(1, 0.02) for the batch normalization scales."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    @staticmethod
    def prior(logits):
        """The target prior is the deep supervision prediction without gradient."""
        return torch.sigmoid(logits).detach()

    def forward(self, image):
        x1 = self.enc1(image)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))
        x5 = self.enc5(self.pool(x4))
        s5 = self.head5(x5)
        if self.pg_hrce is not None:
            x3, x4 = self.pg_hrce(x3, x4, self.prior(s5))

        feats = [x1, x2, x3, x4]
        skips = [t + x for t, x in zip(self.transformer(feats), feats)]
        if self.sr is not None:
            skips = [sr(s) for sr, s in zip(self.sr, skips)]

        d4 = self.dec4(x5, skips[3])
        d3 = self.dec3(d4, skips[2])
        d2 = self.dec2(d3, skips[1])
        d1 = self.dec1(d2, skips[0])
        s3, s2 = self.head3(d3), self.head2(d2)
        if self.psa is not None:
            if self.psa_prior == 'none':
                p = torch.zeros_like(d1[:, :1])
            else:
                p = resize(self.prior(s2 if self.psa_prior == 'p2' else s3), d1.shape[-2:])
            d1 = self.psa(d1, image, p)
        s1 = self.head1(d1)
        if not self.training:
            return torch.sigmoid(s1)

        s5, s4, s3, s2 = (F.interpolate(s, scale_factor=k, mode='bilinear', align_corners=True)
                          for s, k in ((s5, 16), (self.head4(d4), 8), (s3, 4), (s2, 2)))
        s0 = self.fuse(torch.cat((s2, s3, s4, s5, s1), 1))
        return tuple(torch.sigmoid(s) for s in (s5, s4, s3, s2, s0, s1))
