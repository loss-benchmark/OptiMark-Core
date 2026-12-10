from benchmark_core.networks.presets import mlp

MODELS = {
    "light": lambda n_features, n_classes: mlp(n_features, n_classes, (256, 256)),
    "medium": lambda n_features, n_classes: mlp(n_features, n_classes, (256, 256, 64)),
    "heavy": lambda n_features, n_classes: mlp(n_features, n_classes, (256, 256, 128, 64)),
}
