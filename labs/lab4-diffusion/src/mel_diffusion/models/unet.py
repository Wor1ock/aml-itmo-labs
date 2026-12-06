from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time = nn.Linear(time_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.skip: nn.Module = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time(t).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return cast(torch.Tensor, h + self.skip(x))


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.conv(x))


class UNet(nn.Module):
    """A small 2D UNet for 64x101 spectrograms.

    Input channels are ``x_t`` plus the conditioning channels:
    full=3 (x_t, mask, known), mask=2, none=1.
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        channel_mults: tuple[int, ...] = (1, 2, 4),
        num_res_blocks: int = 2,
        time_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.time_dim = time_dim * 4
        self.init = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        self.time_emb = SinusoidalPosEmb(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        ch = base_channels
        for level, mult in enumerate(channel_mults):
            out = base_channels * mult
            blocks = nn.ModuleList(
                [
                    ResBlock(ch if i == 0 else out, out, self.time_dim, dropout)
                    for i in range(num_res_blocks)
                ]
            )
            self.down_blocks.append(blocks)
            ch = out
            self.downsamples.append(Downsample(ch) if level != len(channel_mults) - 1 else nn.Identity())

        self.mid1 = ResBlock(ch, ch, self.time_dim, dropout)
        self.mid2 = ResBlock(ch, ch, self.time_dim, dropout)

        self.up_blocks = nn.ModuleList()
        self.up_projs = nn.ModuleList()
        for level in reversed(range(len(channel_mults))):
            out = base_channels * channel_mults[level]
            self.up_projs.append(nn.Conv2d(ch, out, 1) if ch != out else nn.Identity())
            blocks = nn.ModuleList(
                [
                    ResBlock(out * 2 if i == 0 else out, out, self.time_dim, dropout)
                    for i in range(num_res_blocks)
                ]
            )
            self.up_blocks.append(blocks)
            ch = out

        self.out_norm = nn.GroupNorm(8, ch)
        self.out_conv = nn.Conv2d(ch, 1, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(self.time_emb(t))
        h = self.init(x)
        skips: list[torch.Tensor] = []
        for blocks, down in zip(self.down_blocks, self.downsamples):
            for block in blocks:
                h = block(h, t_emb)
            skips.append(h)
            h = down(h)

        h = self.mid1(h, t_emb)
        h = self.mid2(h, t_emb)

        for level, (proj, blocks) in enumerate(zip(self.up_projs, self.up_blocks)):
            if level > 0:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = proj(h)
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = blocks[0](torch.cat([h, skip], dim=1), t_emb)
            for block in blocks[1:]:
                h = block(h, t_emb)

        return cast(torch.Tensor, self.out_conv(F.silu(self.out_norm(h))))
