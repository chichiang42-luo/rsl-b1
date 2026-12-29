from torch import nn


class RSLEncoder(nn.Module):
    """Map complete 64 × 64 grayscale images to unconstrained embeddings."""

    def __init__(self, dim=128, channels=(16, 32, 64), hidden=256):
        super().__init__()
        if not channels or min(dim, hidden, *channels) < 1:
            raise ValueError("Encoder widths must be positive.")
        layers = []
        n_in, side = 1, 64
        for n_out in channels:
            layers.extend([nn.Conv2d(n_in, n_out, kernel_size=3, stride=2, padding=1),
                           nn.GELU()])
            n_in, side = n_out, (side + 1) // 2
        self.features = nn.Sequential(*layers)
        self.projection = nn.Sequential(nn.Flatten(), nn.Linear(n_in * side * side, hidden),
                                        nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        return self.projection(self.features(x))
