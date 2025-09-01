from torch import nn
import torch
from typing import List
import torch.nn.functional as F



def normalize(in_channels: int):
    return torch.nn.GroupNorm(num_groups=32,
                              num_channels=in_channels,
                              eps=1e-6, affine=True)


def nonlinearity(name: str):
    return getattr(nn, name)()

class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: str = 'SiLU',
        dropout: float = 0.2,
        attn=False,
        conditional_dim = None
    ):
        super().__init__()
        
        self.block1 = nn.Sequential(
            normalize(in_channels),
            nonlinearity(activation),
            nn.Conv2d(in_channels, out_channels, 3, padding=1)
        )
        
        self.block2 = nn.Sequential(
            normalize(out_channels),
            nonlinearity(activation),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )
        
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)

        if attn:
          self.attn = AttentionBlock(out_channels)
        else:
          self.attn = nn.Identity()

        if conditional_dim is not None:
           self.cond_proj = nn.Sequential(
               nonlinearity(activation),
               nn.Linear(conditional_dim, out_channels)
           )

    def forward(self, x: torch.Tensor, cond_embd = None):
        h = self.block1(x)
        if cond_embd is not None:
            cond_embd = self.cond_proj(cond_embd)
            h = h + cond_embd[:, :, None, None] 
        h = self.block2(h)
        return self.attn(self.shortcut(x) + h)


class AttentionBlock(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.norm = normalize(in_channels)
        self.q = nn.Conv2d(in_channels, in_channels, 1)
        self.k = nn.Conv2d(in_channels, in_channels, 1)
        self.v = nn.Conv2d(in_channels, in_channels, 1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x: torch.Tensor):
        h = self.norm(x)
        q = self.q(h)
        k = self.k(h)
        v = self.v(h)

        # Reshape for attention computation
        b, c, h, w = q.shape
        q = q.view(b, c, h * w).transpose(1, 2)  # b, hw, c
        k = k.view(b, c, h * w).transpose(1, 2)  # b, hw, c
        v = v.view(b, c, h * w).transpose(1, 2)  # b, hw, c
        
        # Use scaled dot product attention
        attn_output = F.scaled_dot_product_attention(q, k, v)
        
        # Reshape back
        attn_output = attn_output.transpose(1, 2).view(b, c, h, w)
        h = self.proj_out(attn_output)
        
        return x + h


class DownsampleBlock(nn.Module):
    def __init__(self, channels: int, use_conv: bool = True):
        super().__init__()
        if use_conv:
            self.downsample = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        else:
            self.downsample = nn.AvgPool2d(2, 2)

    def forward(self, x: torch.Tensor):
        return self.downsample(x)


class UpsampleBlock(nn.Module):
    def __init__(self, channels: int, use_conv: bool = True, mode: str = 'nearest'):
        super().__init__()
        self.use_conv = use_conv
        self.mode = mode
        if use_conv:
            self.upsample = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor):
        x = F.interpolate(x, scale_factor=2.0, mode=self.mode)
        if self.use_conv:
            x = self.upsample(x)
        return x


