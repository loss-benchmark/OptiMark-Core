from benchmark_core.networks import architecture_zoo as zoo
from benchmark_core.networks.presets import init_xavier

PRESETS = False

MODELS = {
    "light": lambda n_features, n_classes: init_xavier(zoo.MLP(n_features, n_classes, (32, 32, 32), act="tanh")),
}

BATCH_SIZES = {
    "light": 16,
}
