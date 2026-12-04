import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
                                 nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x + self.proj(attention.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    """Pre-LN ViT; tied4 stores exactly one block and calls it four times."""

    def __init__(self, architecture, num_classes=100, image_size=128,
                 patch_size=16, dim=192, heads=3, mlp_ratio=4):
        super().__init__()
        if architecture not in {"untied1", "untied4", "tied4"}:
            raise ValueError(architecture)
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        self.architecture = architecture
        self.depth = 1 if architecture == "untied1" else 4
        self.patch = nn.Conv2d(3, dim, patch_size, patch_size)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, (image_size // patch_size) ** 2 + 1, dim))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        # Initialize common components before any architecture-dependent allocations.
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        self.blocks = nn.ModuleList([
            Block(dim, heads, mlp_ratio)
            for _ in range(1 if architecture == "tied4" else self.depth)
        ])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def readout(self, state):
        return self.head(self.norm(state)[:, 0])

    def forward(self, image, depth=None, return_states=False):
        depth = self.depth if depth is None else depth
        if depth < 0 or (self.architecture != "tied4" and depth > self.depth):
            raise ValueError("Only tied4 can extrapolate beyond trained depth")
        x = self.patch((image - self.mean) / self.std).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1) + self.pos
        states = [x]
        for k in range(depth):
            x = self.blocks[0 if self.architecture == "tied4" else k](x)
            if return_states:
                states.append(x)
        logits = self.readout(x)
        return (logits, states) if return_states else logits


def make_model(config, architecture, seed, num_classes):
    torch.manual_seed(seed)
    return VisionTransformer(architecture, num_classes=num_classes, **{
        key: config[key] for key in ("image_size", "patch_size", "dim", "heads", "mlp_ratio")
    })
