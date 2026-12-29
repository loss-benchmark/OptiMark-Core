from benchmark_core.networks import architecture_zoo as zoo

SHAPE = (1, 40)
PRESETS = False

MODELS = {
    "light": lambda n_features, n_classes: zoo.ConvNet(SHAPE, n_classes, (32, 32, 32)),
}

BATCH_SIZES = {
    "light": 64,
}
