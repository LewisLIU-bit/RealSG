"""MuViSeg LGv2 inference on pooled, pair-conditioned 24D descriptors.

Adapted from muviseg/muviseg-codeRelease: lightglue_v2.py and
third_party/segmast3r_patches/double_softmax_matcher.py. No second backbone.

MIT License

Copyright (c) 2026 The MuViSeg Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Third-party components (MASt3R, VGGT, SegMASt3R, LightGlue, RoMa,
object-rel-nav / RoboHop / ObjectReact, SAM 2, FastSAM) remain under their
respective upstream licenses. See third_party/README.md.
"""
import torch
from torch import nn
from torch.nn import functional as F


class AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_norm = nn.LayerNorm(128)
        self.self_qkv = nn.Linear(128, 384, bias=False)
        self.self_out = nn.Linear(128, 128, bias=False)
        self.cross_norm = nn.LayerNorm(128)
        self.cross_norm_ctx = nn.LayerNorm(128)
        self.cross_q = nn.Linear(128, 128, bias=False)
        self.cross_kv = nn.Linear(128, 256, bias=False)
        self.cross_out = nn.Linear(128, 128, bias=False)
        self.ffn = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 512),
                                 nn.GELU(), nn.Linear(512, 128))

    @staticmethod
    def attend(q, k, v):
        heads = [x.unflatten(-1, (4, 32)).transpose(1, 2) for x in (q, k, v)]
        return F.scaled_dot_product_attention(*heads).transpose(1, 2).flatten(2)

    def within(self, x):
        qkv = self.self_qkv(self.self_norm(x)).chunk(3, dim=-1)
        return x + self.self_out(self.attend(*qkv))

    def across(self, x, context):
        q = self.cross_q(self.cross_norm(x))
        k, v = self.cross_kv(self.cross_norm_ctx(context)).chunk(2, dim=-1)
        return x + self.cross_out(self.attend(q, k, v))

    def forward(self, a, b):
        a, b = self.within(a), self.within(b)
        # The released model uses the updated first view for the reverse pass.
        a = self.across(a, b)
        b = self.across(b, a)
        return a + self.ffn(a), b + self.ffn(b)


class LGv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.ModuleDict({'net': nn.Sequential(nn.Linear(24, 64), nn.GELU(),
                                                       nn.LayerNorm(64), nn.Linear(64, 128))})
        self.attn_layers = nn.ModuleList(AttentionBlock() for _ in range(3))
        self.matcher = nn.ModuleDict({'matchability': nn.Sequential(nn.Linear(128, 128),
                                                                   nn.ReLU(), nn.Linear(128, 1))})

    def forward(self, a, b):
        a, b = self.proj.net(a), self.proj.net(b)
        for layer in self.attn_layers:
            a, b = layer(a, b)
        sim = torch.einsum('bmd,bnd->bmn', a, b) / 128 ** 0.5
        mutual = F.log_softmax(sim, dim=-1) + F.log_softmax(sim, dim=-2)
        return mutual, self.matcher.matchability(a).squeeze(-1), self.matcher.matchability(b).squeeze(-1)
