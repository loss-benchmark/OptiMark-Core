"""Network families for tabular data.

BatchNorm is not used, because its running statistics are not parameters and no optimizer would update them.
"""

import torch
import torch.nn as nn

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


class MLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: tuple[int, ...], act: str = "relu", layer_norm: bool = False):
        super().__init__()
        layers: list[nn.Module] = []
        width = n_in
        for size in hidden:
            layers += [nn.Linear(width, size)] + ([nn.LayerNorm(size)] if layer_norm else []) + [ACTIVATIONS[act]()]
            width = size
        layers.append(nn.Linear(width, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    """Residual block of two linear layers with LayerNorm at the input."""

    def __init__(self, width: int, act: str = "relu"):
        super().__init__()
        self.body = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), ACTIVATIONS[act](), nn.Linear(width, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ResidualMLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, width: int, blocks: int, act: str = "relu"):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(n_in, width), ACTIVATIONS[act]()]
        layers += [ResidualBlock(width, act) for _ in range(blocks)]
        layers += [nn.LayerNorm(width), nn.Linear(width, n_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
