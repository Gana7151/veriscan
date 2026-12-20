import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50


class SemanticBranch(nn.Module):
    def __init__(self, out_dim: int = 512, pretrained: bool = True):
        super().__init__()
        bb = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = bb.layer1, bb.layer2, bb.layer3, bb.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(nn.Linear(2048, out_dim), nn.ReLU(inplace=True))

    def forward(self, x):
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.proj(torch.flatten(self.pool(x), 1))


def gram_matrix(f: torch.Tensor) -> torch.Tensor:
    guard = contextlib.nullcontext() if torch.jit.is_tracing() else torch.autocast(device_type=f.device.type, enabled=False)
    with guard:
        f = f.float()
        b, c, h, w = f.shape
        f = f.reshape(b, c, h * w)
        return torch.bmm(f, f.transpose(1, 2)) / (h * w)


class TextureBranch(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        lap = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], dtype=torch.float32)
        self.register_buffer("lap", lap.repeat(3, 1, 1, 1))  # (3, 1, 3, 3)

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.b1, self.b2, self.b3 = block(6, 32), block(32, 64), block(64, 64)
        self.pool = nn.MaxPool2d(2)
        gram_dim = 32 * 32 + 64 * 64 + 64 * 64
        self.gram_norm = nn.LayerNorm(gram_dim)
        self.mlp = nn.Sequential(nn.Linear(gram_dim, 256), nn.ReLU(inplace=True),
                                 nn.Dropout(0.2), nn.Linear(256, out_dim), nn.ReLU(inplace=True))

    def forward(self, x):
        hp = torch.clamp(F.conv2d(x, self.lap, padding=1, groups=3), -3.0, 3.0)
        f1 = self.b1(torch.cat([x, hp], dim=1))
        f2 = self.b2(self.pool(f1))
        f3 = self.b3(self.pool(f2))
        grams = [gram_matrix(f).flatten(1) for f in (f1, f2, f3)]
        return self.mlp(self.gram_norm(torch.cat(grams, dim=1)))


def _build_srm_kernels() -> torch.Tensor:
    """Three 5x5 SRM high-pass residual filters replicated per RGB channel (9, 1, 5, 5)."""
    k1 = torch.tensor([
        [-1,  2, -2,  2, -1],
        [ 2, -6,  8, -6,  2],
        [-2,  8,-12,  8, -2],
        [ 2, -6,  8, -6,  2],
        [-1,  2, -2,  2, -1],
    ], dtype=torch.float32) / 12.0

    k2 = torch.tensor([
        [0, 0,  0, 0, 0],
        [0, 0,  1, 0, 0],
        [0, 1, -4, 1, 0],
        [0, 0,  1, 0, 0],
        [0, 0,  0, 0, 0],
    ], dtype=torch.float32) / 4.0

    k3 = torch.tensor([
        [0,  0,  0,  0, 0],
        [0, -1,  2, -1, 0],
        [0,  2, -4,  2, 0],
        [0, -1,  2, -1, 0],
        [0,  0,  0,  0, 0],
    ], dtype=torch.float32) / 4.0

    base = torch.stack([k1, k2, k3], dim=0)  # (3, 5, 5)
    # Repeat for each RGB channel for depthwise-grouped conv (groups=3 -> 9 output channels)
    return base.repeat(3, 1, 1).unsqueeze(1)  # (9, 1, 5, 5)


class CooccurrenceBranch(nn.Module):
    """In-graph SRM high-pass residual CNN (Option B: single-input ONNX)."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.register_buffer("srm", _build_srm_kernels())
        self.features = nn.Sequential(
            nn.Conv2d(9, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
        )
        self.mlp = nn.Sequential(
            nn.Flatten(1),
            nn.LayerNorm(1024),
            nn.Linear(1024, 256), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(256, out_dim), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        res = F.conv2d(x, self.srm, padding=2, groups=3)
        res = torch.clamp(res, -3.0, 3.0)
        return self.mlp(self.features(res))


class FusionHead(nn.Module):
    def __init__(self, dims=(512, 128, 128), hidden: int = 256, dropout: float = 0.3, use_gate: bool = True):
        super().__init__()
        total = sum(dims)
        self.use_gate = use_gate
        self.norm_s = nn.LayerNorm(dims[0])
        self.norm_t = nn.LayerNorm(dims[1])
        self.norm_c = nn.LayerNorm(dims[2])
        self.gate = nn.Sequential(nn.Linear(total, 64), nn.ReLU(inplace=True), nn.Linear(64, 3))
        self.cls = nn.Sequential(nn.Linear(total, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                 nn.Linear(hidden, 2))

    def reset(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.LayerNorm)):
                m.reset_parameters()

    def forward(self, fs, ft, fc, branch_drop_p: float = 0.0):
        fs, ft, fc = self.norm_s(fs), self.norm_t(ft), self.norm_c(fc)
        if self.training and branch_drop_p > 0.0:
            keep_s = (torch.rand(fs.size(0), 1, device=fs.device) >= branch_drop_p).to(fs.dtype)
            fs = fs * keep_s / (1.0 - branch_drop_p)
        z = torch.cat([fs, ft, fc], dim=1)
        if self.use_gate:
            w = self.gate(z).softmax(dim=-1)
        else:
            w = z.new_full((z.size(0), 3), 1.0 / 3.0)
        zw = torch.cat([fs * w[:, 0:1], ft * w[:, 1:2], fc * w[:, 2:3]], dim=1) * 3.0
        return self.cls(zw), w


class VeriscanHybrid(nn.Module):
    def __init__(self, pretrained: bool = True, dims=(512, 128, 128), hidden: int = 256,
                 dropout: float = 0.3, use_gate: bool = True):
        super().__init__()
        self.semantic = SemanticBranch(dims[0], pretrained)
        self.texture = TextureBranch(dims[1])
        self.cooc = CooccurrenceBranch(dims[2])
        self.fusion = FusionHead(dims, hidden, dropout, use_gate)
        self.aux = nn.ModuleList([nn.Linear(d, 2) for d in dims])

    def extract(self, image):
        return self.semantic(image), self.texture(image), self.cooc(image)

    def aux_logits(self, fs, ft, fc):
        return torch.stack([self.aux[0](fs), self.aux[1](ft), self.aux[2](fc)], dim=1)

    def forward(self, image):
        fs, ft, fc = self.extract(image)
        logits, weights = self.fusion(fs, ft, fc)
        return logits, weights, self.aux_logits(fs, ft, fc)


def count_params(model: VeriscanHybrid) -> dict:
    n = lambda m: sum(p.numel() for p in m.parameters())
    parts = {"semantic": n(model.semantic), "texture": n(model.texture), "cooc": n(model.cooc),
             "fusion": n(model.fusion), "aux": n(model.aux)}
    parts["total"] = sum(parts.values())
    return parts
