"""LDP-v2 projector (MobileVLM V2) adapted to PaliGemma2 with a warm start.

MobileVLM V2's LDP-v2 is: pointwise projection -> 2x2 average pooling -> PEG
(3x3 depthwise conv with a residual connection). Here the pointwise projection
is PaliGemma's own pretrained projector (a single Linear 1152 -> 2304), and the
PEG's conv is zero-initialised, so at step 0 the output is exactly
"average of every 2x2 block of the original visual tokens" and the LLM already
understands it. With warm_start=False everything is randomly initialised
(used for the warm-start ablation).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LDPv2Projector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, out_tokens: int = 256):
        super().__init__()
        side = math.isqrt(out_tokens)
        assert side * side == out_tokens, f"out_tokens must be a square number, got {out_tokens}"
        self.out_side = side
        # Named `linear` like PaliGemmaMultiModalProjector so its weights load 1:1.
        self.linear = nn.Linear(in_dim, out_dim, bias=True)
        self.peg = nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim, bias=True)

    @torch.no_grad()
    def warm_start(self, pretrained_projector: nn.Module):
        """Copy PaliGemma's projector weights and zero the PEG so the output starts as pooled original tokens."""
        self.linear.load_state_dict(pretrained_projector.linear.state_dict())
        nn.init.zeros_(self.peg.weight)
        nn.init.zeros_(self.peg.bias)

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        # image_features: [B, N, in_dim] from SigLIP, N = side_in ** 2
        x = self.linear(image_features)
        b, n, c = x.shape
        side_in = math.isqrt(n)
        x = x.transpose(1, 2).reshape(b, c, side_in, side_in)
        if side_in % self.out_side == 0:
            k = side_in // self.out_side
            x = F.avg_pool2d(x, kernel_size=k, stride=k)
        else:
            x = F.adaptive_avg_pool2d(x, self.out_side)
        x = x + self.peg(x)
        return x.flatten(2).transpose(1, 2)
