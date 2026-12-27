from benchmark_core.networks import architecture_zoo as zoo
from benchmark_core.networks.presets import init_xavier

PRESETS = False

MODELS = {
    "micro": lambda n_features, n_classes: init_xavier(zoo.MLP(n_features, n_classes, (16, 16))),
    "light": lambda n_features, n_classes: init_xavier(zoo.MLP(n_features, n_classes, (48, 48))),
    "medium": lambda n_features, n_classes: init_xavier(zoo.MLP(n_features, n_classes, (96, 96, 96), layer_norm=True)),
    "heavy": lambda n_features, n_classes: init_xavier(zoo.ResidualMLP(n_features, n_classes, 128, 2)),
    "huge": lambda n_features, n_classes: init_xavier(zoo.ResidualMLP(n_features, n_classes, 256, 2)),
}

# All models share one batch size, so that only the number of parameters differs between them.
BATCH_SIZES = {
    "micro": 16,
    "light": 16,
    "medium": 16,
    "heavy": 16,
    "huge": 16,
}
