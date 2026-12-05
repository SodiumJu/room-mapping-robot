"""
unet.py - policy / value network for the exploration agent (RL_design.md 6.1).

    obs map 5x128x128 + 4 scalars (broadcast as 4 constant planes)  ->  9 x 128 x 128
      encoder : residual blocks, 128 -> 64 -> 32 -> 16 -> 8   (stride-2 convs)
      middle  : residual block + KataGo-style global pooling (every cell sees the whole map) + residual block
      decoder : upsample back to 128, concatenating the encoder feature map of the same size (U-Net skips)
      policy  : 1x1 conv -> 128x128 logits -> illegal cells (mask == False) set to -inf
      value   : mean+max pool of the 8x8 middle features + the scalars -> MLP -> 1 number

Default widths (32, 64, 96, 128, 192) -> about 3.5 M parameters.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c):
    return nn.GroupNorm(min(8, c), c)


class ResBlock(nn.Module):
    """pre-activation residual block: GN -> SiLU -> 3x3 conv, twice, + skip"""

    def __init__(self, cin, cout):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class GlobalPool(nn.Module):
    """KataGo-style: add a projection of the global mean / max back to every cell"""

    def __init__(self, c):
        super().__init__()
        self.norm = _gn(c)
        self.fc = nn.Linear(2 * c, c)

    def forward(self, x):
        h = F.silu(self.norm(x))
        g = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return x + self.fc(g)[:, :, None, None]


class UNetPolicy(nn.Module):
    def __init__(self, in_ch=5, n_scalars=4, widths=(32, 64, 96, 128, 192), blocks=1):
        super().__init__()
        self.n_scalars = n_scalars
        w = list(widths)
        self.stem = nn.Conv2d(in_ch + n_scalars, w[0], 3, padding=1)
        self.enc = nn.ModuleList()
        self.down = nn.ModuleList()
        for i in range(len(w) - 1):
            self.enc.append(nn.Sequential(*[ResBlock(w[i], w[i]) for _ in range(blocks)]))
            self.down.append(nn.Conv2d(w[i], w[i + 1], 3, stride=2, padding=1))
        self.mid = nn.Sequential(ResBlock(w[-1], w[-1]), GlobalPool(w[-1]), ResBlock(w[-1], w[-1]))
        self.dec = nn.ModuleList()
        for i in reversed(range(len(w) - 1)):
            self.dec.append(ResBlock(w[i + 1] + w[i], w[i]))
        self.pi_head = nn.Sequential(_gn(w[0]), nn.SiLU(), nn.Conv2d(w[0], 1, 1))
        self.v_head = nn.Sequential(nn.Linear(2 * w[-1] + n_scalars, 256), nn.SiLU(), nn.Linear(256, 1))

    def forward(self, maps, scalars, mask=None):
        """maps [B,5,H,W] float, scalars [B,4], mask [B,H,W] bool (True = legal)
        returns logits [B, H*W] (float32, illegal = -inf) and value [B] (float32)"""
        B, _, H, W = maps.shape
        x = torch.cat([maps, scalars[:, :, None, None].expand(B, self.n_scalars, H, W)], dim=1)
        x = self.stem(x)
        skips = []
        for enc, down in zip(self.enc, self.down):
            x = enc(x)
            skips.append(x)
            x = down(x)
        x = self.mid(x)
        mid = x
        for dec, s in zip(self.dec, reversed(skips)):
            x = F.interpolate(x, size=s.shape[-2:], mode="nearest")
            x = dec(torch.cat([x, s], dim=1))
        logits = self.pi_head(x).float().reshape(B, H * W)
        if mask is not None:
            logits = logits.masked_fill(~mask.reshape(B, H * W), float("-inf"))
        g = torch.cat([mid.mean(dim=(2, 3)), mid.amax(dim=(2, 3)), scalars], dim=1)
        value = self.v_head(g.float() if g.dtype != torch.float32 else g).float().squeeze(-1)
        return logits, value


def masked_entropy(logits):
    """entropy of a categorical with -inf logits (0 * -inf must not give nan)"""
    logp = torch.log_softmax(logits, dim=-1)
    p = logp.exp()
    return -(p * torch.where(torch.isfinite(logp), logp, torch.zeros_like(logp))).sum(-1)


if __name__ == "__main__":
    net = UNetPolicy()
    n = sum(p.numel() for p in net.parameters())
    m = torch.zeros(2, 5, 128, 128); s = torch.zeros(2, 4); k = torch.ones(2, 128, 128, dtype=torch.bool)
    lg, v = net(m, s, k)
    print(f"parameters: {n / 1e6:.2f} M   logits {tuple(lg.shape)}   value {tuple(v.shape)}")
