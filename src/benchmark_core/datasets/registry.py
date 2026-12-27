import importlib
import importlib.util
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.nn import Module
from torch.utils.data import Dataset, TensorDataset

from benchmark_core import dataset_files
from benchmark_core.networks.presets import ModelFactory, preset_factories

DATA_DIR = Path(__file__).resolve().parent / "data"
CUSTOM_NETWORKS = "benchmark_core.networks.custom"

# Keyed by dataset id. "data_set" is called once, when a runner is built.
DATA_SETS: dict[str, dict[str, Callable[[], Dataset]]] = {}

# Keyed by dataset id, then by the runner's `model_name` argument.
MODELS: dict[str, dict[str, Callable[[], Module]]] = {}

# Keyed like MODELS. A size is a number of samples or "full" for the whole dataset.
BATCH_SIZES: dict[str, dict[str, int | str]] = {}


class ArrayDataset:
    """One dataset file, read on first use and kept in memory after."""

    def __init__(self, path: Path):
        self.path = path
        self._arrays: tuple[np.ndarray, np.ndarray, int] | None = None
        self._dataset: TensorDataset | None = None

    def _load(self) -> tuple[np.ndarray, np.ndarray, int]:
        if self._arrays is None:
            self._arrays = dataset_files.load_arrays(self.path)
        return self._arrays

    def dataset(self) -> TensorDataset:
        if self._dataset is None:
            X, y, _ = self._load()
            self._dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return self._dataset

    def shape(self) -> tuple[int, int]:
        """(feature count, class count), what a network needs to fit the data."""
        X, _, n_classes = self._load()
        return X.shape[1], n_classes


def _custom_module(dataset_id: str):
    name = f"{CUSTOM_NETWORKS}.{dataset_id}"
    return importlib.import_module(name) if importlib.util.find_spec(name) is not None else None


def custom_networks(dataset_id: str) -> dict[str, ModelFactory]:
    """The ``MODELS`` of ``networks/custom/<dataset_id>.py``, or nothing."""
    module = _custom_module(dataset_id)
    if module is None:
        return {}
    models = getattr(module, "MODELS", None)
    if not isinstance(models, dict) or not all(callable(f) for f in models.values()):
        raise TypeError(f"{module.__name__} must define MODELS = {{name: factory(n_features, n_classes)}}")
    return models


def custom_batch_sizes(dataset_id: str) -> dict[str, int | str]:
    module = _custom_module(dataset_id)
    sizes = getattr(module, "BATCH_SIZES", {}) if module is not None else {}
    if not isinstance(sizes, dict) or not all(
        size == "full" or (isinstance(size, int) and not isinstance(size, bool) and size > 0) for size in sizes.values()
    ):
        raise TypeError(f'{CUSTOM_NETWORKS}.{dataset_id}: BATCH_SIZES values must be positive ints or "full"')
    return sizes


def register(dataset_id: str, path: Path) -> None:
    source = ArrayDataset(path)
    module = _custom_module(dataset_id)
    presets = preset_factories() if getattr(module, "PRESETS", True) else {}
    factories = {**presets, **custom_networks(dataset_id)}
    if "light" in factories:
        factories["default"] = factories["light"]  # follows a custom "light" as well
    sizes = custom_batch_sizes(dataset_id)
    unknown = set(sizes) - set(factories)
    if unknown:
        raise ValueError(f"{CUSTOM_NETWORKS}.{dataset_id}: BATCH_SIZES names unknown models {sorted(unknown)}")
    if "light" in sizes:
        sizes = {**sizes, "default": sizes["light"]}
    BATCH_SIZES[dataset_id] = sizes
    DATA_SETS[dataset_id] = {"data_set": source.dataset}
    # The runner calls these without arguments; the shape comes from the data,
    # which the runner has already loaded by then, so nothing is read twice.
    MODELS[dataset_id] = {name: (lambda f=factory: f(*source.shape())) for name, factory in factories.items()}


def discover(data_dir: Path = DATA_DIR) -> list[str]:
    """Registers every ``*.npz`` in ``data_dir``; returns the ids found."""
    ids = []
    for path in sorted(data_dir.glob("*.npz")):
        dataset_files.check_dataset_id(path.stem)
        register(path.stem, path)
        ids.append(path.stem)
    return ids
