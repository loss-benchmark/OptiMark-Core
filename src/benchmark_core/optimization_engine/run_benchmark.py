import argparse
import inspect
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

from benchmark_core.datasets import BATCH_SIZES, DATA_SETS
from benchmark_core.optimization_engine import BenchmarkRunner, StopCondition
from benchmark_core.optimization_engine.optimizers import BUILTIN_OPTIMIZERS
from benchmark_core.plotting.benchmark_analyzer import BenchmarkAnalyzer


def make_run_dir(first_optimizer: str, dataset: str, now: datetime, root: str | Path = "reports") -> Path:
    base = f"{Path(first_optimizer).stem}-{dataset}-{now:%Y%m%d-%H%M%S-%f}"
    run_dir = Path(root) / base
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_run_config(run_dir: Path, args: argparse.Namespace, optimizers: dict, argv: list[str], now: datetime) -> Path:
    optimizer_specs = {
        name: {"implementation": impl if isinstance(impl, str) else impl.__name__, "params": dict(params)}
        for name, (impl, params) in optimizers.items()
    }

    config = {
        "command": ["python", "-m", __spec__.name, *argv[1:]],
        "started_at": now.isoformat(timespec="seconds"),
        "args": vars(args),
        "batch_sizes": {
            model: args.batch_size if args.batch_size is not None else BATCH_SIZES.get(args.dataset, {}).get(model)
            for model in args.model
        },
        "optimizers": optimizer_specs,
    }
    path = run_dir / "config.yaml"
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return path


def batch_size_arg(value: str) -> int | str:
    if value == "full":
        return value
    size = int(value)
    if size < 1:
        raise argparse.ArgumentTypeError("batch size must be a positive int or 'full'")
    return size


def val_frac_arg(value: str) -> float:
    frac = float(value)
    if not 0 <= frac < 1:
        raise argparse.ArgumentTypeError("val fraction must be in [0, 1)")
    return frac


def opt_params_arg(value: str) -> dict:
    params = json.loads(value)
    if not isinstance(params, dict):
        raise argparse.ArgumentTypeError("optimizer params must be a JSON object")
    return params


def main():
    parser = argparse.ArgumentParser(description="Run optimizer benchmarks")
    parser.add_argument(
        "--dataset",
        required=True,
        # The registry is the only list of datasets there is; a hard-coded one
        # would drift from what the runner can actually load.
        choices=sorted(DATA_SETS),
    )
    parser.add_argument(
        "--model",
        nargs="+",
        default=["light"],
        help="Model architecture(s) to use (default: ['light'])",
    )
    parser.add_argument("--optimizer", nargs="+", help="Path to custom optimizer file or builtin name")
    parser.add_argument("--max-gradients", type=int, default=None)
    parser.add_argument("--max-db-reaches", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--batch-size",
        type=batch_size_arg,
        default=None,
        help="Override the task's own batch size (BATCH_SIZES in networks/custom/<dataset>.py); an int or 'full'",
    )
    parser.add_argument(
        "--eval-size",
        type=int,
        default=10_000,
        help="Rows of the fixed set the results are measured on (default: 10000, whole dataset if smaller)",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=None,
        help="Samples between two measurements (default: dataset size / 20)",
    )
    parser.add_argument(
        "--val-frac",
        type=val_frac_arg,
        default=0.0,
        help="Fraction of the dataset held out of the batches and measured as val_loss/val_accuracy "
        "(default: 0, no split; at most --eval-size rows are measured)",
    )
    parser.add_argument(
        "--opt-params",
        type=opt_params_arg,
        default={},
        help="JSON object overriding the hyperparameters of every --optimizer, e.g. '{\"lr\": 0.003}'",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate benchmark plots after run",
    )
    parser.add_argument(
        "--verbose-ipc",
        action="store_true",
        help="Enable verbose IPC pipe and shared memory logging",
    )
    args = parser.parse_args()
    if not args.optimizer:
        parser.print_help()
        return

    optimizers = {}
    for name in args.optimizer:
        if name in BUILTIN_OPTIMIZERS:
            impl, params = BUILTIN_OPTIMIZERS[name]
            optimizers[name] = (impl, {**params, **args.opt_params})
            unknown = set(args.opt_params) - set(inspect.signature(impl).parameters)
            if unknown:
                print(f"WARNING: {name} has no parameter {sorted(unknown)}, it only reaches its **config")
        elif Path(name).exists():
            optimizers[name] = (str(Path(name).resolve()), dict(args.opt_params))
        else:
            print(f"Optimizer not found: {name}")
            print(f"Available: {list(BUILTIN_OPTIMIZERS.keys())}")
            sys.exit(1)

    # Build stop condition
    stop_condition = StopCondition(
        max_gradient_count=args.max_gradients,
        max_database_reaches=args.max_db_reaches,
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
    )

    now = datetime.now()
    run_dir = make_run_dir(args.optimizer[0], args.dataset, now)
    # saving configuration from cli to yaml file
    write_run_config(run_dir, args, optimizers, sys.argv, now)
    all_results = {}

    for current_model in args.model:
        runner = BenchmarkRunner(
            dataset_name=args.dataset,
            model_name=current_model,
            stop_condition=stop_condition,
            batch_size=args.batch_size,
            random_seed=args.seed,
            report_dir=str(run_dir),
            verbose_ipc=args.verbose_ipc,
            eval_size=args.eval_size,
            eval_every=args.eval_every,
            val_frac=args.val_frac,
        )

        model_results = runner.compare(optimizers)

        for opt_name, result in model_results.items():
            run_identifier = f"{current_model}_{opt_name}"
            result.optimizer_name = run_identifier
            all_results[run_identifier] = result

    if args.plot:
        analyzer = BenchmarkAnalyzer(output_dir=str(run_dir))
        analyzer.plot_results(all_results)

    print(f"Results saved to: {run_dir}")


if __name__ == "__main__":
    main()
