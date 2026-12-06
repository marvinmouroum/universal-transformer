"""Canonical RMSNorm (Zhang & Sennrich 2019, "Root Mean Square Layer
Normalization").

    RMSNorm(x) = x / RMS(x) * g,    RMS(x) = sqrt(mean(x_i^2) + eps)

vs. LayerNorm (Vaswani 2017, Eq. 4 uses the LayerNormalization of Ba et
al. 2016): LayerNorm first SUBTRACTS the mean, then scales by the std;
RMSNorm drops the mean-centering — only the rescaling remains. Half the
normalization statistics, ~same training quality at this scale, and the
form every Llama-style model since has shipped. Like LayerNorm it is
applied per position; `g` is a learned per-channel gain (no bias).
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Scale each position's vector to unit RMS, then apply a learned gain."""

    def __init__(self, n_embd, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n_embd))

    def forward(self, x):
        # keep the norm in float32 even in half precision runs
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).type_as(x) * self.weight
