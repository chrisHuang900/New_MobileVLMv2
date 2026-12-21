"""LDP-v2 projector (MobileVLM V2) adapted to PaliGemma2 with a warm start.

MobileVLM V2's LDP-v2 is: pointwise projection -> 2x2 average pooling -> PEG
(3x3 depthwise conv with a residual connection). Here the pointwise projection
is PaliGemma's own pretrained projector (a single Linear 1152 -> 2304), and the
PEG's conv is zero-initialised, so at step 0 the output is exactly
"average of every 2x2 block of the original visual tokens" and the LLM already
understands it. With warm_start=False everything is randomly initialised
(used for the warm-start ablation).

downsample="unshuffle" replaces the fixed average pooling with pixel unshuffle
(space-to-depth): each 2x2 block of SigLIP features is concatenated into one
4*1152-dim vector and a learnable Linear 4608 -> 2304 does projection and
downsampling together. Average pooling discards the differences between
neighbouring patches (fine text strokes); here the Linear can learn to keep them.
Warm start uses [W/4, W/4, W/4, W/4], which equals the avgpool path exactly.

mlp=True adds MobileVLM V2's nonlinearity: the paper's feature transform is Linear -> GELU -> Linear, applied per
token before pooling. A single Linear commutes with average pooling (W @ mean(x) == mean(W @ x)), so on its own it
cannot change what pooling throws away; a nonlinearity before the pooling can encode within-block differences in a
form that survives averaging. To keep the warm start the MLP is a residual branch,
linear(x) + mlp(x), with mlp's last layer zero-initialised (step 0 output unchanged).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LDPv2Projector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, out_tokens: int = 256, downsample: str = "avgpool",
                 in_tokens: int = None, mlp: bool = False):
        super().__init__()
        side = math.isqrt(out_tokens)
        assert side * side == out_tokens, f"out_tokens must be a square number, got {out_tokens}"
        assert downsample in ("avgpool", "unshuffle"), downsample
        self.out_side = side
        self.downsample = downsample
        self.k = 1
        if downsample == "unshuffle":
            side_in = math.isqrt(in_tokens)
            assert side_in * side_in == in_tokens and side_in % side == 0, \
                f"unshuffle needs a square input grid divisible by the output grid, got {in_tokens} -> {out_tokens}"
            self.k = side_in // side
        # Named `linear` like PaliGemmaMultiModalProjector so its weights load 1:1 (avgpool mode).
        self.linear = nn.Linear(in_dim * self.k * self.k, out_dim, bias=True)
        self.mlp = nn.Sequential(nn.Linear(in_dim * self.k * self.k, out_dim), nn.GELU(),
                                 nn.Linear(out_dim, out_dim)) if mlp else None
        self.peg = nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim, bias=True)

    @torch.no_grad()
    def warm_start(self, pretrained_projector: nn.Module):
        """Copy PaliGemma's projector weights and zero the PEG so the output starts as pooled original tokens."""
        w, b = pretrained_projector.linear.weight, pretrained_projector.linear.bias
        # unshuffle: one copy of W per position in the k x k block, scaled 1/k^2 -> W @ mean(block) + b.
        self.linear.weight.copy_(torch.cat([w] * (self.k * self.k), dim=1) / (self.k * self.k))
        self.linear.bias.copy_(b)
        nn.init.zeros_(self.peg.weight)
        nn.init.zeros_(self.peg.bias)
        if self.mlp is not None:
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)

    def _project(self, x):
        return self.linear(x) if self.mlp is None else self.linear(x) + self.mlp(x)

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        # image_features: [B, N, in_dim] from SigLIP, N = side_in ** 2
        if self.downsample == "unshuffle":
            b, n, c = image_features.shape
            s, k = self.out_side, self.k
            # [B, s*k, s*k, C] -> [B, s, s, k*k*C]; the k*k block is laid out (row, col) then channels.
            x = image_features.reshape(b, s, k, s, k, c).permute(0, 1, 3, 2, 4, 5).reshape(b, s * s, k * k * c)
            x = self._project(x).transpose(1, 2).reshape(b, -1, s, s)
            x = x + self.peg(x)
            return x.flatten(2).transpose(1, 2)
        x = self._project(image_features)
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
