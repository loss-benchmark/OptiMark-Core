# OptiMark-Core

## 1. Overview

This repository contains a local benchmark suite for testing, comparing, and analyzing optimization algorithms on neural network training. You write an optimizer as a single NumPy class with a `step` method, and the benchmark runs it next to built-in baselines (Adam, SGD, CMA-ES, Differential Evolution and others) on the same datasets, models and budgets. Gradient-based and gradient-free optimizers are measured the same way: gradient evaluations, database reaches, loss and accuracy over time. The suite is modular, so adding custom optimization algorithms and new datasets, or swapping neural network architectures, takes a single file each.

## 2. Installation

To get started with this project, follow these steps:

1. **Clone the repository**

   ```sh
   git clone https://github.com/loss-benchmark/OptiMark-Core
   cd OptiMark-Core
   ```

2. **Install dependencies**

   Using **uv** (recommended):
   ```sh
   uv sync               # core dependencies (NumPy optimizers, CPU)
   uv sync --extra gpu   # + CuPy optimizers (NVIDIA GPU, CUDA 13)
   ```

   Using **pip** (Python 3.11+):
   ```sh
   python -m venv .venv
   source .venv/bin/activate   # Linux/macOS
   .venv\Scripts\activate      # Windows

   pip install -e .            # core dependencies
   pip install -e ".[gpu]"     # + CuPy optimizers
   ```

## 3. Getting started

You can run benchmarks using the `benchmark_core.optimization_engine.run_benchmark` module.

examples:

```sh
uv run -m benchmark_core.optimization_engine.run_benchmark --dataset student_performance --optimizer numpy_adam --max-epochs 10
```

```sh
uv run -m benchmark_core.optimization_engine.run_benchmark \
    --dataset credit_score \
    --model credit_score_light credit_score_medium \
    --optimizer numpy_adam numpy_sgd_momentum numpy_cma-es \
    --max-epochs 20 \
    --max-db-reaches 500000 \
    --batch-size 64 \
    --seed 123 \
    --plot
```

In PowerShell, use `` ` `` instead of `\` at the end of each line.

Each optimizer is run on each model passed to `--model`. For a given model, all optimizers start from the same initial weights and see the data in the same order.

### Arguments

To check all possible arguments please run
```sh
uv run -m benchmark_core.optimization_engine.run_benchmark --help
```

| Argument | Default | |
|---|---|---|
| `--dataset` | required | `credit_score` or `student_performance` |
| `--optimizer` | required | one or more built-in names, or paths to custom optimizer files |
| `--model` | `light` | one or more model architectures for the dataset |
| `--max-epochs` | | stop after N passes over the dataset |
| `--max-db-reaches` | | stop after N samples processed |
| `--max-steps` | | stop after N optimizer steps (one mini-batch each) |
| `--max-gradients` | | stop after N gradient computations |
| `--batch-size` | `32` | |
| `--eval-size` | `10000` | rows of the fixed set results are measured on; the whole dataset if it is smaller |
| `--eval-every` | dataset size / 20 | samples processed between two measurements |
| `--seed` | `42` | |
| `--plot` | off | generate comparison and performance plots, saved in the run's folder |
| `--verbose-ipc` | off | enable verbose IPC pipe and shared memory logging |

At least one stop condition is required. `--max-gradients` never stops a gradient-free optimizer, so it has to be combined with one of the others.

To compare gradient-based and gradient-free optimizers, limit the run with `--max-db-reaches`. One epoch is one pass of mini-batches, so it costs a population method many more samples than a gradient method. `--batch-size` equal to the dataset size makes every evaluation use the whole dataset (deterministic full-batch mode).

Every run gets its own folder `reports/<first optimizer>-<dataset>-<YYYYMMDD-HHMMSS-microseconds>/` with `config.yaml` (the full configuration of the run), two CSVs per optimizer and model and, with `--plot`, the comparison plots:

- `<optimizer>-<model>.csv`: one row per optimizer step, with the loss of the optimizer's current solution on that step's mini-batch;
- `<optimizer>-<model>-eval.csv`: loss and accuracy of the optimizer's current solution on the fixed evaluation set, every `--eval-every` samples. These values are the run's results: the final row, the comparison table and the plots come from them.

### Available datasets, models and optimizers

| `--dataset` | Samples | Features | Classes |
|---|---|---|---|
| `credit_score` | 100 000 | 47 | 3 |
| `student_performance` | 2 392 | 12 | 5 |

**Models:** every dataset gets the presets `micro` (8), `light` (32), `medium` (64-64) and `heavy` (128-128-64), see section 7. `micro` is small enough for simple gradient-free methods. Each dataset also has its own: `credit_score_light|medium|heavy` and `student_performance_light|medium|heavy`. An unknown name prints the list of available ones.

The dataset-specific sizes are relative to that dataset, not to the presets, so `light` and `heavy` mean different scales depending on the model family:

| `--model` | Hidden layers | Parameters (`credit_score`) | Parameters (`student_performance`) |
|---|---|---|---|
| `micro` | 8 | 411 | 149 |
| `light` / `medium` / `heavy` | 32 / 64-64 / 128-128-64 | 1 635 / 7 427 / 31 107 | 581 / 5 317 / 26 757 |
| `credit_score_light` / `_medium` / `_heavy` | 256-256 / 256-256-64 / 256-256-128-64 | 78 851 / 94 723 / 119 427 | – |
| `student_performance_light` / `_medium` / `_heavy` | 16-5 / 30-12-5 / 30-16-8-5 | – | 323 / 857 / 1 097 |

Compare results by parameter count, not by the size word: `credit_score_light` is larger than the `heavy` preset, and `student_performance_heavy` is smaller than the `light` preset.

**Optimizers:** `numpy_adam`, `numpy_adamw`, `numpy_lion`, `numpy_rmsprop`, `numpy_sgd`, `numpy_sgd_momentum`, `numpy_cma-es`, `numpy_de`, `numpy_des`. With CuPy installed, the same set is also available on GPU without the `numpy_` prefix. Their hyperparameters are in `optimizers/registry.py`.

## 4. Files Structure

```text
├── data/private/           <- Raw datasets: CSV files, preparation scripts and manifest.toml (section 6).
├── reports/                <- Generated metrics and plots, one folder per run.
├── scripts/
│   └── prepare_datasets.py <- Turns the raw data into the dataset files the engine discovers.
└── src/benchmark_core/
    ├── datasets/data/      <- One <id>.npz file per dataset.
    ├── networks/           <- Preset networks for every dataset, custom/ for per-dataset ones.
    └── optimization_engine/
        ├── optimizer_protocols/ <- Base classes for optimizers, with two minimal examples.
        └── optimizers/
            ├── numpy/, cupy/    <- Built-in optimizers. (PUT YOUR CUSTOM OPTIMIZER HERE)
            ├── registry.py      <- Names available to --optimizer.
            └── validation/      <- verify_optimizer: checks a new optimizer file.
```

## 5. Adding a New Optimizer

1. Create a new python script inside `src/benchmark_core/optimization_engine/optimizers/numpy/` (or `cupy/`, e.g., `my_optimizer.py`).
2. Create your optimizer class inheriting from `benchmark_core.optimization_engine.optimizer_protocols.NumpyBenchmarkOptimizer` (or `CupyBenchmarkOptimizer`). The model's parameters arrive as a flat NumPy (CuPy) vector in `self.params`.
3. Implement the `step(self, evaluator: ModelEvaluator) -> bool` method.
    - Inside `step()`, you can call `evaluator.evaluate_with_grad(params)`, `evaluator.grad(params)` or `evaluator.evaluate(params)` depending on whether your optimizer needs gradients.
    - Update `self.params`.
    - Return `True` if the optimizer has converged, `False` otherwise.

   ```python
   from benchmark_core.optimization_engine.optimizer_protocols import NumpyBenchmarkOptimizer


   class MySGD(NumpyBenchmarkOptimizer):
       def __init__(self, initial_params, lr=0.01, **config):
           super().__init__(initial_params, lr=lr, **config)
           self.lr = lr

       def step(self, evaluator) -> bool:
           loss, grad = evaluator.evaluate_with_grad(self.params)
           self.params = self.params - self.lr * grad
           return False
   ```

4. Add your new optimizer to the `BUILTIN_OPTIMIZERS` registry located in `src/benchmark_core/optimization_engine/optimizers/registry.py`, together with its hyperparameters, e.g. `"numpy_my_sgd": (MySGD, {"lr": 0.01})`. A CuPy optimizer belongs in the block that is skipped where CuPy does not load, so that a CPU-only host keeps the NumPy entries.
    - *Alternatively, you can test it directly without registering by passing the path to the file using `--optimizer path/to/my_optimizer.py`. The file should contain one optimizer class, which is created with its default arguments.*
5. Check the file before benchmarking it:

   ```sh
   uv run -m benchmark_core.optimization_engine.optimizers.validation.verify_optimizer path/to/my_optimizer.py
   ```

### What gets counted

- One `step` uses one mini-batch: every evaluator call within the same `step` sees the same batch, and the next `step` gets the next one. A population method can therefore compare its candidates on equal terms.
- Every evaluator call counts `batch_size` database reaches, even when it reuses the batch of the current `step`. `evaluate_with_grad` and `grad` also count one gradient. A population method that evaluates 20 candidates per `step` uses 20 × `batch_size` database reaches.
- Stop conditions on database reaches and gradients are checked before every evaluator call. When one is reached, the optimizer is stopped, even in the middle of `step`. `--max-steps` and `--max-epochs` are checked between steps.
- Results are measured on `self.params`, the solution the optimizer reports after each `step`: set it to your current answer at the end of every `step` (a population method: its mean or its best candidate). Points evaluated but never written to `self.params` do not count. The runner warns when `self.params` still holds the initial weights at the end of a run, and `verify_optimizer` checks this as well. Results are computed on a fixed evaluation set (`--eval-size`), every `--eval-every` samples and once at the end. This measurement is not counted in the budget, and its time is left out of the reported wall time.
- The optimizer runs in a separate process, so its file has to import cleanly on its own.

## 6. Adding a New Dataset

Every `<id>.npz` in `src/benchmark_core/datasets/data/` is a dataset: it becomes a `--dataset` choice and gets the networks of section 7, with nothing to register. The .npz files hold the preprocessed numpy arrays and are built from the raw data in `data/private/`:

```text
data/private/
├── csv/            <- raw CSV files
├── prepare/<id>.py <- scripts for data preprocessing: prepare(df) -> (X, y)
└── manifest.toml   <- [datasets.<id>] csv = "file.csv"
```

How to add a new dataset?

1. Put the CSV in `csv/`, write `prepare/<id>.py` and add the dataset to `manifest.toml`:

   ```toml
   [datasets.my_dataset]
   csv = "my_file.csv"
   read_csv = { sep = ";" }   # optional, passed to pandas.read_csv
   ```

2. Run `uv run python scripts/prepare_datasets.py --only <id>`.

The script standardises every feature (mean 0, standard deviation 1) and numbers the label values as classes 0, 1, 2, ... Check the number of classes it prints. Dataset ids may use letters, digits, `-` and `_`.

A dataset that does not come from such a file (for example one that ships with a library) can be registered by hand. For `run_benchmark` to see it, add the registration at the end of `src/benchmark_core/datasets/__init__.py`, after the `discover()` call:

```python
# src/benchmark_core/datasets/__init__.py, after discover()
DATA_SETS["my_dataset"] = {"data_set": load_my_dataset}  # returns a torch Dataset
MODELS["my_dataset"] = {"light": MyNetwork}  # callables taking no arguments
```

`--model` defaults to `light`, so register a model under that name or pass `--model` explicitly.

## 7. Configuring Model Architectures for a Dataset

Every dataset gets the presets in `src/benchmark_core/networks/presets.py`: `micro`, `light`, `medium` and `heavy` MLPs (`default` is `light`). Their linear layers start from Xavier-uniform weights and zero biases. Their input and output sizes come from the data, so a new dataset needs no model code.

To add an architecture for one dataset, create `src/benchmark_core/networks/custom/<id>.py`:

```python
from benchmark_core.networks.presets import mlp

MODELS = {
    "wide": lambda n_features, n_classes: mlp(n_features, n_classes, (256,)),
}
```

It is picked up by its file name and selected with `--dataset <id> --model wide`. Any `nn.Module` works; `mlp(...)` builds one like the presets. Reusing a preset's name replaces that preset for the dataset.

## 8. Development

```sh
uv run pytest tests
uv run ruff check .
```

## 9. Poster

OptiMark was presented at ML in PL 2026.

<img src="docs/poster.png" alt="ML in PL 2026 poster" width="50%">
