"""Blocks of the SCTransNet baseline (Yuan et al., IEEE TGRS 2024), adapted from https://github.com/xdFai/SCTransNet.

The layer normalization is computed in single precision. Under mixed precision, the variance of the tokens overflows
in half precision once their spread is large, which changes the network that is trained.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = None
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                                          nn.BatchNorm2d(out_channels))

    def forward(self, x):
        residual = x if self.shortcut is None else self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(out)) + residual)


class ChannelEmbeddings(nn.Module):
    def __init__(self, patch_size, channels):
        super().__init__()
        self.patch_embeddings = nn.Conv2d(channels, channels, kernel_size=patch_size, stride=patch_size)
        self.position_embeddings = nn.Parameter(torch.zeros(1, 1, channels))  # unused, kept as in SCTransNet

    def forward(self, x):
        return self.patch_embeddings(x)


class Reconstruct(nn.Module):
    def __init__(self, channels, scale_factor):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm = nn.BatchNorm2d(channels)
        self.activation = nn.ReLU(inplace=True)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        return self.activation(self.norm(self.conv(x)))


class LayerNorm(nn.Module):
    """Layer normalization over the channels of a (B, C, H, W) feature, in single precision."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        h, w = x.shape[-2:]
        dtype = x.dtype
        x = rearrange(x, 'b c h w -> b (h w) c').float()
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        x = ((x - mean) / torch.sqrt(var + 1e-5) * self.weight + self.bias).to(dtype)
        return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class ChannelCrossAttention(nn.Module):
    """Spatial-embedded single-head channel cross-attention: queries from each level, keys and values from all levels."""

    def __init__(self, channels, kv_size):
        super().__init__()
        self.kv_size = kv_size
        self.psi = nn.InstanceNorm2d(1)
        self.mhead1, self.mhead2, self.mhead3, self.mhead4 = (nn.Conv2d(c, c, kernel_size=1, bias=False) for c in channels)
        self.mheadk = nn.Conv2d(kv_size, kv_size, kernel_size=1, bias=False)
        self.mheadv = nn.Conv2d(kv_size, kv_size, kernel_size=1, bias=False)
        self.q1, self.q2, self.q3, self.q4 = (nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c // 2, bias=False)
                                              for c in channels)
        self.k = nn.Conv2d(kv_size, kv_size, kernel_size=3, padding=1, groups=kv_size, bias=False)
        self.v = nn.Conv2d(kv_size, kv_size, kernel_size=3, padding=1, groups=kv_size, bias=False)
        self.project_out1, self.project_out2, self.project_out3, self.project_out4 = (
            nn.Conv2d(c, c, kernel_size=1, bias=False) for c in channels)

    def forward(self, embs, emb_all):
        h, w = emb_all.shape[-2:]
        k = F.normalize(rearrange(self.k(self.mheadk(emb_all)), 'b c h w -> b 1 c (h w)'), dim=-1)
        v = rearrange(self.v(self.mheadv(emb_all)), 'b c h w -> b 1 c (h w)')
        outs = []
        for i, emb in enumerate(embs, 1):
            q = getattr(self, f'q{i}')(getattr(self, f'mhead{i}')(emb))
            q = F.normalize(rearrange(q, 'b c h w -> b 1 c (h w)'), dim=-1)
            attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.kv_size)
            attn = torch.softmax(self.psi(attn), dim=3)
            out = rearrange((attn @ v).mean(dim=1), 'b c (h w) -> b c h w', h=h, w=w)
            outs.append(getattr(self, f'project_out{i}')(out))
        return outs


class ECA(nn.Module):
    def __init__(self, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Sequential(nn.Conv1d(1, 1, kernel_size=k_size, padding=k_size // 2, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c = x.shape[:2]
        return self.conv(self.avg_pool(x).view(b, 1, c)).view(b, c, 1, 1) * x


class FeedForward(nn.Module):
    """Complementary feed-forward network."""

    def __init__(self, dim, expansion=2.66):
        super().__init__()
        hidden = int(dim * expansion)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=False)
        self.dwconv3x3 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.dwconv5x5 = nn.Conv2d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False)
        self.project_out = nn.Conv2d(hidden * 2, dim, kernel_size=1, bias=False)
        self.eca = ECA()

    def forward(self, x):
        x3, x5 = self.project_in(x).chunk(2, dim=1)
        x = torch.cat([F.relu(self.dwconv3x3(x3)), F.relu(self.dwconv5x5(x5))], dim=1)
        return self.eca(self.project_out(x))


class SCTB(nn.Module):
    """Spatial-channel cross transformer block."""

    def __init__(self, channels, kv_size):
        super().__init__()
        self.attn_norm1, self.attn_norm2, self.attn_norm3, self.attn_norm4 = (LayerNorm(c) for c in channels)
        self.attn_norm = LayerNorm(kv_size)
        self.channel_attn = ChannelCrossAttention(channels, kv_size)
        self.ffn_norm1, self.ffn_norm2, self.ffn_norm3, self.ffn_norm4 = (LayerNorm(c) for c in channels)
        self.ffn1, self.ffn2, self.ffn3, self.ffn4 = (FeedForward(c) for c in channels)

    def forward(self, embs):
        emb_all = torch.cat(embs, dim=1)
        normed = [getattr(self, f'attn_norm{i}')(e) for i, e in enumerate(embs, 1)]
        attn = self.channel_attn(normed, self.attn_norm(emb_all))
        outs = []
        for i, (e, a) in enumerate(zip(embs, attn), 1):
            e = e + a
            outs.append(getattr(self, f'ffn{i}')(getattr(self, f'ffn_norm{i}')(e)) + e)
        return outs


class Encoder(nn.Module):
    def __init__(self, channels, kv_size, num_layers):
        super().__init__()
        self.layer = nn.ModuleList([copy.deepcopy(SCTB(channels, kv_size)) for _ in range(num_layers)])
        self.encoder_norm1, self.encoder_norm2, self.encoder_norm3, self.encoder_norm4 = (LayerNorm(c) for c in channels)

    def forward(self, embs):
        for block in self.layer:
            embs = block(embs)
        return [getattr(self, f'encoder_norm{i}')(e) for i, e in enumerate(embs, 1)]


class ChannelTransformer(nn.Module):
    """Returns, for each of the four encoder features, the sum of the Transformer output and the feature."""

    def __init__(self, channels=(32, 64, 128, 256), patch_sizes=(16, 8, 4, 2), num_layers=4):
        super().__init__()
        self.embeddings_1, self.embeddings_2, self.embeddings_3, self.embeddings_4 = (
            ChannelEmbeddings(p, c) for p, c in zip(patch_sizes, channels))
        self.encoder = Encoder(channels, sum(channels), num_layers)
        self.reconstruct_1, self.reconstruct_2, self.reconstruct_3, self.reconstruct_4 = (
            Reconstruct(c, p) for p, c in zip(patch_sizes, channels))

    def forward(self, feats):
        embs = [getattr(self, f'embeddings_{i}')(x) for i, x in enumerate(feats, 1)]
        embs = self.encoder(embs)
        return [getattr(self, f'reconstruct_{i}')(e) + x for i, (e, x) in enumerate(zip(embs, feats), 1)]


class CBR(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(self.norm(self.conv(x)))


class CCA(nn.Module):
    """Channel cross-attention between the skip feature x and the upsampled decoder feature g."""

    def __init__(self, channels):
        super().__init__()
        self.mlp_x = nn.Sequential(nn.Flatten(), nn.Linear(channels, channels))
        self.mlp_g = nn.Sequential(nn.Flatten(), nn.Linear(channels, channels))

    def forward(self, g, x):
        avg_x = F.avg_pool2d(x, x.shape[-2:])
        avg_g = F.avg_pool2d(g, g.shape[-2:])
        scale = torch.sigmoid((self.mlp_x(avg_x) + self.mlp_g(avg_g)) / 2.0)
        return F.relu(x * scale[:, :, None, None])


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2)
        self.coatt = CCA(in_channels // 2)
        self.nConvs = nn.Sequential(CBR(in_channels, out_channels), CBR(out_channels, out_channels))

    def forward(self, x, skip):
        up = self.up(x)
        return self.nConvs(torch.cat([self.coatt(g=up, x=skip), up], dim=1))
