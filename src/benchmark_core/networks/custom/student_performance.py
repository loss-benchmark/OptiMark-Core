from benchmark_core.networks.presets import mlp

MODELS = {
    "light": lambda n_features, n_classes: mlp(n_features, n_classes, (16, 5)),
    "medium": lambda n_features, n_classes: mlp(n_features, n_classes, (30, 12, 5)),
    "heavy": lambda n_features, n_classes: mlp(n_features, n_classes, (30, 16, 8, 5)),
}
