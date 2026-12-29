"""Network families for images, signals, texts and tabular data.

Every network takes the flat feature vector of a sample and reshapes it on its own.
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


class ConvNet(nn.Module):
    """Convolutional network for images of shape (C, H, W) or signals of shape (C, L).

    It has one convolution per entry of widths, with max pooling between them.
    The features are averaged over all positions before the final linear layer.
    """

    def __init__(self, shape: tuple[int, ...], n_out: int, widths: tuple[int, ...]):
        super().__init__()
        self.shape = tuple(shape)
        is_image = len(shape) == 3
        conv = nn.Conv2d if is_image else nn.Conv1d
        pool = nn.MaxPool2d if is_image else nn.MaxPool1d
        average = nn.AdaptiveAvgPool2d if is_image else nn.AdaptiveAvgPool1d
        layers: list[nn.Module] = []
        channels = shape[0]
        for i, width in enumerate(widths):
            if i > 0:
                layers.append(pool(2))
            layers += [conv(channels, width, kernel_size=3, padding=1), nn.ReLU()]
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(average(1), nn.Flatten(), nn.Linear(channels, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x.view(-1, *self.shape)))


class MeanEmbedding(nn.Module):
    """Classifies the mean of the token embeddings, where padding (id 0) is ignored."""

    def __init__(self, vocab: int, n_out: int, dim: int, hidden: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        self.head = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.long()
        keep = (tokens != 0).unsqueeze(-1).float()
        return self.head((self.embedding(tokens) * keep).sum(1) / keep.sum(1).clamp(min=1))
