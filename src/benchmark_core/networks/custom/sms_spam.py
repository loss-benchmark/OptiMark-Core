from benchmark_core.networks import architecture_zoo as zoo

# The vocabulary size must match the token ids stored in the dataset.
VOCAB = 1000
PRESETS = False

MODELS = {
    "medium": lambda n_features, n_classes: zoo.MeanEmbedding(VOCAB, n_classes, 32, hidden=64),
}

BATCH_SIZES = {
    "medium": 128,
}
