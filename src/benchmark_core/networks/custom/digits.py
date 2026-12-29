from benchmark_core.networks import architecture_zoo as zoo

SHAPE = (1, 8, 8)
PRESETS = False

MODELS = {
    "micro": lambda n_features, n_classes: zoo.ConvNet(SHAPE, n_classes, (8, 16)),
}

BATCH_SIZES = {
    "micro": "full",
}
