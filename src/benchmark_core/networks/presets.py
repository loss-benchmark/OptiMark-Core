from collections.abc import Callable

import torch.nn as nn

# Hidden layer widths. "default" is what BenchmarkRunner selects when no model
# is named; the CLI's own default is "light", so the two agree.
PRESETS: dict[str, tuple[int, ...]] = {
    "micro": (8,),
    "light": (32,),
    "medium": (64, 64),
    "heavy": (128, 128, 64),
}
PRESETS["default"] = PRESETS["light"]

ModelFactory = Callable[[int, int], nn.Module]


def init_xavier(model: nn.Module) -> nn.Module:
    """Xavier-uniform weights and zero biases for every linear layer."""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    return model


def mlp(n_features: int, n_classes: int, hidden: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = n_features
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU()]
        width = size
    layers.append(nn.Linear(width, n_classes))
    return init_xavier(nn.Sequential(*layers))


def preset_factories() -> dict[str, ModelFactory]:
    return {
        name: (lambda n_features, n_classes, h=hidden: mlp(n_features, n_classes, h))
        for name, hidden in PRESETS.items()
    }
