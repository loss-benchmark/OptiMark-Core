"""
BenchmarkRunner - Runs any optimizer against datasets and collects metrics

Abstract:
1. Load dataset and model from predefined configurations
2. Wrap them in ModelEvaluator
3. Run the optimizer until stop condition
4. Collect and report results
TODO: 5. Plotting
"""

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.data import DataLoader, Subset

from benchmark_core.custom_logging import Log
from benchmark_core.datasets import BATCH_SIZES, DATA_SETS, MODELS
from benchmark_core.metrics.stop_metrics import StopReason
from benchmark_core.optimization_engine.evaluator import ModelEvaluator
from benchmark_core.optimization_engine.evaluator_dtos import PyTorchTensorEvaluatorDto
from benchmark_core.optimization_engine.ipc import (
    create_ipc_worker,
    handle_ipc_operation,
    shutdown_ipc_worker,
)
from benchmark_core.optimization_engine.models import Operation, OperationResponse
from benchmark_core.optimization_engine.optimizer_protocols import BenchmarkableOptimizer

VAL_SPLIT_SEED = 778


@dataclass
class BenchmarkResult:
    """Results from a benchmark run."""

    optimizer_name: str
    dataset_name: str

    # Stop info
    stop_reason: StopReason
    total_steps: int
    total_epochs: int
    wall_time_seconds: float

    # Metrics
    final_loss: float
    final_accuracy: float
    gradient_count: int
    database_reaches: int

    loss_history: list[float] = field(default_factory=list)
    accuracy_history: list[float] = field(default_factory=list)
    gradient_history: list[int] = field(default_factory=list)
    database_reaches_history: list[int] = field(default_factory=list)
    time_history: list[float] = field(default_factory=list)
    epoch_history: list[float] = field(default_factory=list)
    val_loss_history: list[float] = field(default_factory=list)
    val_accuracy_history: list[float] = field(default_factory=list)

    model_name: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer_name,
            "dataset": self.dataset_name,
            "model": self.model_name,
            "stop_reason": self.stop_reason.name,
            "steps": self.total_steps,
            "epochs": self.total_epochs,
            "wall_time": self.wall_time_seconds,
            "final_loss": self.final_loss,
            "final_accuracy": self.final_accuracy,
            "gradient_count": self.gradient_count,
            "database_reaches": self.database_reaches,
        }


@dataclass
class StopCondition:
    """When to stop the benchmark."""

    max_gradient_count: int | None = None
    max_database_reaches: int | None = None
    max_epochs: int | None = None
    max_steps: int | None = None

    def __post_init__(self):

        _limits = {
            "max_gradient_count": self.max_gradient_count,
            "max_database_reaches": self.max_database_reaches,
            "max_epochs": self.max_epochs,
            "max_steps": self.max_steps,
        }

        if all(v is None for v in _limits.values()):
            raise ValueError("At least one stop condition required")

        invalid_conditions = [limit for limit, val in _limits.items() if val is not None and val <= 0]
        if invalid_conditions:
            raise ValueError("Condition requirements needs to be greater than 0")

        # max_gradient_count can stop only gradient based optimizers therefore
        # in case user provide both types of optimizers one limit that can stop both types of optimizers
        # needs to be provided
        if all(v is None for v in (self.max_database_reaches, self.max_epochs, self.max_steps)):
            raise ValueError(
                "max_gradient_count alone does not stop gradient-free optimizers (they use 0 gradients). "
                "Also set max_database_reaches, max_epochs or max_steps "
                "(CLI: --max-db-reaches, --max-epochs or --max-steps)."
            )


class BenchmarkRunner:
    """
    Runs optimizers against datasets and collects metrics

    Usage:
        runner = BenchmarkRunner(
            dataset_name="digits",
            stop_condition=StopCondition(max_gradient_count=5000)
        )
        result = runner.run(MyOptimizer, lr=0.01)
    """

    def __init__(
        self,
        dataset_name: str,
        stop_condition: StopCondition,
        model_name: str = "default",
        batch_size: int | None = None,
        random_seed: int = 2137,
        log_interval: int = 10,
        device: str | None = None,
        report_dir: str = "reports",
        verbose_ipc: bool = False,
        eval_size: int = 10_000,
        eval_every: int | None = None,
        val_frac: float = 0.0,
    ):
        if dataset_name not in DATA_SETS:
            raise ValueError(f"Unknown dataset: {dataset_name}. Registered: {sorted(DATA_SETS)}")
        models = MODELS.get(dataset_name, {})
        if model_name not in models:
            raise ValueError(f"Unknown model for {dataset_name}: {model_name}. Available: {sorted(models)}")

        if batch_size is None:
            batch_size = BATCH_SIZES.get(dataset_name, {}).get(model_name)
            if batch_size is None:
                raise ValueError(
                    f"No batch size for {dataset_name}/{model_name}: add it to BATCH_SIZES in "
                    f"networks/custom/{dataset_name}.py, or pass batch_size (--batch-size) explicitly"
                )

        self.dataset_name = dataset_name
        self.model_name = model_name
        self.stop_condition = stop_condition
        self.random_seed = random_seed
        self.log_interval = log_interval
        self.verbose_ipc = verbose_ipc

        self.report_dir: str = report_dir
        # Set device
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.dataset = DATA_SETS[dataset_name]["data_set"]()
        # The validation split is part of the task, so it does not depend on the seed of the run.
        self.val_inputs = self.val_targets = None
        if val_frac > 0:
            rows = torch.randperm(len(self.dataset), generator=torch.Generator().manual_seed(VAL_SPLIT_SEED)).tolist()
            n_val = int(val_frac * len(self.dataset))
            if not 0 < n_val < len(self.dataset):
                raise ValueError(f"val_frac={val_frac} leaves no validation or no training rows")
            val_set = Subset(self.dataset, rows[: min(n_val, eval_size)])
            self.dataset = Subset(self.dataset, rows[n_val:])
            inputs, targets = next(iter(DataLoader(val_set, batch_size=len(val_set))))
            self.val_inputs = inputs.to(self.device)
            self.val_targets = targets.to(self.device)
        self.model_factory = models[model_name]
        self.batch_size = len(self.dataset) if batch_size == "full" else batch_size

        # Loss and accuracy are measured on a fixed set outside the budget
        eval_set = self.dataset
        if len(eval_set) > eval_size:
            rows = torch.randperm(len(eval_set), generator=torch.Generator().manual_seed(random_seed))[:eval_size]
            eval_set = Subset(eval_set, rows.tolist())
        inputs, targets = next(iter(DataLoader(eval_set, batch_size=len(eval_set))))
        self.eval_inputs = inputs.to(self.device)
        self.eval_targets = targets.to(self.device)
        # Samples consumed between two measurements, by default 20 per pass over the data.
        self.eval_every = eval_every or max(1, len(self.dataset) // 20)

    def run(
        self,
        optimizer_class: type[BenchmarkableOptimizer] | str,
        optimizer_name: str | None = None,
        **optimizer_config,
    ) -> BenchmarkResult:
        """
        Run benchmark for a single optimizer

        Args:
            optimizer_class: The optimizer class (or file path) to benchmark
            optimizer_name: Name for logging (defaults to class name)
            **optimizer_config: Arguments passed to optimizer.__init__

        Returns:
            BenchmarkResult with all metrics
        """
        name = optimizer_name or (optimizer_class if isinstance(optimizer_class, str) else optimizer_class.__name__)

        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)

        model = self.model_factory()
        model.to(self.device)

        initial_params = parameters_to_vector(model.parameters()).detach().clone()
        start_params = initial_params.clone()  # initial_params is shared with the worker and gets overwritten

        # metric counters
        gradient_count = 0
        database_reaches = 0

        def metrics_callback(db_inc: int, grad_inc: int):
            nonlocal gradient_count, database_reaches
            database_reaches += db_inc
            gradient_count += grad_inc

        train_loader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True)
        criterion = CrossEntropyLoss()

        evaluator = ModelEvaluator(
            model=model,
            criterion=criterion,
            device=self.device,
            metrics_callback=metrics_callback,
        )
        evaluator.set_output_type(PyTorchTensorEvaluatorDto)

        shared, parent_opt, child_opt, opt_process = create_ipc_worker(
            initial_params=initial_params,
            initial_batch_size=min(self.batch_size, len(self.dataset)),
            param_count=evaluator.param_count,
            optimizer_class=optimizer_class,
            optimizer_config=optimizer_config,
            verbose_ipc=self.verbose_ipc,
            random_seed=self.random_seed,
        )

        log = Log(
            output_file=f"{Path(name).stem}-{self.model_name}.csv",
            base_dir=self.report_dir,
        )

        loss_history = []
        accuracy_history = []
        gradient_history = []
        database_reaches_history = []
        time_history = []
        epoch_history = []
        val_loss_history = []
        val_accuracy_history = []
        step_count = 0
        epoch_count = 0
        epoch_progress = 0.0
        stop_reason = None

        start_time = time.time()
        eval_seconds = 0.0
        next_eval = 0

        def measure() -> None:
            """Loss and accuracy of the optimizer's current solution on the fixed set; not counted, not timed."""
            nonlocal eval_seconds, next_eval
            started = time.time()
            vector_to_parameters(shared["best_params"], model.parameters())
            model.eval()
            with torch.no_grad():
                outputs = model(self.eval_inputs)
                loss_history.append(criterion(outputs, self.eval_targets).item())
                accuracy_history.append(100 * (outputs.argmax(1) == self.eval_targets).float().mean().item())
                if self.val_inputs is not None:
                    outputs = model(self.val_inputs)
                    val_loss_history.append(criterion(outputs, self.val_targets).item())
                    val_accuracy_history.append(100 * (outputs.argmax(1) == self.val_targets).float().mean().item())
            eval_seconds += time.time() - started
            gradient_history.append(gradient_count)
            database_reaches_history.append(database_reaches)
            epoch_history.append(epoch_progress)
            time_history.append(time.time() - start_time - eval_seconds)
            while next_eval <= database_reaches:
                next_eval += self.eval_every

        measure()

        opt_process.start()
        child_opt.close()

        try:
            converged = False
            msg = parent_opt.recv()

            # main loop
            while stop_reason is None:
                epoch_losses = []
                epoch_correct = 0
                epoch_total = 0

                for batch_index, (inputs, targets) in enumerate(train_loader):
                    if self.stop_condition.max_steps and step_count >= self.stop_condition.max_steps:
                        stop_reason = StopReason.MAX_STEPS
                        break

                    evaluator.set_batch(inputs, targets)

                    if int(shared["batch_size"].item()) != evaluator.batch_size:
                        shared["batch_size"][0] = evaluator.batch_size

                    # One batch per optimizer step: every request until the step ends sees this batch
                    while msg not in (Operation.STEP_END, Operation.CONVERGED):
                        # Checking stop conditions BEFORE every request
                        if (
                            self.stop_condition.max_gradient_count
                            and gradient_count >= self.stop_condition.max_gradient_count
                        ):
                            stop_reason = StopReason.GRADIENT_LIMIT
                            break
                        if (
                            self.stop_condition.max_database_reaches
                            and database_reaches >= self.stop_condition.max_database_reaches
                        ):
                            stop_reason = StopReason.DATABASE_LIMIT
                            break
                        msg = handle_ipc_operation(msg, parent_opt, evaluator, shared)
                    if stop_reason is not None:
                        break

                    converged = msg == Operation.CONVERGED
                    step_count += 1
                    epoch_progress = epoch_count + (batch_index + 1) / len(train_loader)

                    vector_to_parameters(
                        shared["best_params"],
                        model.parameters(),
                    )

                    model.eval()

                    with torch.no_grad():
                        outputs = model(inputs.to(self.device))
                        loss = criterion(outputs, targets.to(self.device))
                        _, predicted = torch.max(outputs, 1)
                        correct = (predicted == targets.to(self.device)).sum().item()

                    epoch_losses.append(loss.item())
                    epoch_correct += correct
                    epoch_total += targets.size(0)

                    # Log periodically
                    log.log(
                        mini_batches=step_count,
                        samples=database_reaches,
                        gradients=gradient_count,
                        train_loss=round(loss.item(), 4),
                        save_interval=self.log_interval,
                    )

                    if database_reaches >= next_eval or converged:
                        measure()

                    if converged:
                        stop_reason = StopReason.OPTIMIZER_CONVERGED
                        break

                    parent_opt.send(OperationResponse.OK)
                    msg = parent_opt.recv()

                if epoch_losses:
                    avg_loss = sum(epoch_losses) / len(epoch_losses)
                    accuracy = 100 * epoch_correct / epoch_total

                    if not self.verbose_ipc:
                        print(
                            f"Epoch {epoch_count + 1}: batch_loss={avg_loss:.4f}, "
                            f"batch_acc={accuracy:.2f}%, eval_loss={loss_history[-1]:.4f}, "
                            f"eval_acc={accuracy_history[-1]:.2f}%, grads={gradient_count}, "
                            f"db_reaches={database_reaches}"
                        )
                if stop_reason is not None:
                    break

                epoch_count += 1

                if self.stop_condition.max_epochs and epoch_count >= self.stop_condition.max_epochs:
                    stop_reason = StopReason.EPOCH_LIMIT
                    break

            if database_reaches_history[-1] != database_reaches:
                measure()
            if step_count and torch.equal(shared["best_params"], start_params):
                print(
                    f"WARNING: {name}: optimizer.params still equals the initial weights after {step_count} steps, "
                    "so the result is that of the untrained model. Either step() never sets self.params "
                    "(results are measured on it), or the optimizer found nothing better than the start."
                )
        finally:
            shutdown_ipc_worker(parent_opt, opt_process)

        wall_time = time.time() - start_time - eval_seconds
        log.save_to_csv()

        header = ["samples", "gradients", "epoch", "time", "eval_loss", "eval_accuracy"]
        columns = [
            database_reaches_history,
            gradient_history,
            [round(e, 4) for e in epoch_history],
            [round(t, 3) for t in time_history],
            [round(v, 4) for v in loss_history],
            [round(v, 2) for v in accuracy_history],
        ]
        if self.val_inputs is not None:
            header += ["val_loss", "val_accuracy"]
            columns += [[round(v, 4) for v in val_loss_history], [round(v, 2) for v in val_accuracy_history]]
        with open(Path(self.report_dir) / f"{Path(name).stem}-{self.model_name}-eval.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(zip(*columns, strict=True))

        final_loss = loss_history[-1] if loss_history else float("inf")
        final_accuracy = accuracy_history[-1] if accuracy_history else 0.0

        return BenchmarkResult(
            optimizer_name=name,
            dataset_name=self.dataset_name,
            model_name=self.model_name,
            stop_reason=stop_reason or StopReason.EPOCH_LIMIT,
            total_steps=step_count,
            total_epochs=epoch_count,
            wall_time_seconds=wall_time,
            final_loss=final_loss,
            final_accuracy=final_accuracy,
            gradient_count=gradient_count,
            database_reaches=database_reaches,
            loss_history=loss_history,
            accuracy_history=accuracy_history,
            gradient_history=gradient_history,
            database_reaches_history=database_reaches_history,
            time_history=time_history,
            epoch_history=epoch_history,
            val_loss_history=val_loss_history,
            val_accuracy_history=val_accuracy_history,
        )

    def compare(
        self,
        optimizers: dict[str, tuple],
    ) -> dict[str, BenchmarkResult]:
        sc = self.stop_condition
        stop_parts = []
        if sc.max_gradient_count:
            stop_parts.append(f"gradients={sc.max_gradient_count}")
        if sc.max_database_reaches:
            stop_parts.append(f"db_reaches={sc.max_database_reaches}")
        if sc.max_epochs:
            stop_parts.append(f"epochs={sc.max_epochs}")
        if sc.max_steps:
            stop_parts.append(f"steps={sc.max_steps}")

        print(f"\n{'=' * 60}")
        if len(optimizers) > 1:
            print(f"Comparing:  {', '.join(optimizers.keys())}")
        else:
            print(f"Running:    {', '.join(optimizers.keys())}")
        print(f"Dataset:    {self.dataset_name}")
        print(f"Model:      {self.model_name}")
        print(f"Batch size: {self.batch_size}")
        print(f"Eval set:   {len(self.eval_targets)} rows, every {self.eval_every} samples")
        if self.val_inputs is not None:
            print(f"Val set:    {len(self.val_targets)} rows, {len(self.dataset)} left for the batches")
        print(f"Seed:       {self.random_seed}")
        print(f"Stop:       {', '.join(stop_parts)}")
        print(f"{'=' * 60}")

        results = {}
        for name, (cls, config) in optimizers.items():
            print(f"\n{'=' * 50}")
            print(f"Running: Optimizer '{name}' on Model '{self.model_name}'")
            print("=" * 50)
            results[name] = self.run(cls, optimizer_name=name, **config)

        print(f"\n{'=' * 60}")
        print(f"Comparison results for model: {self.model_name}")
        print("=" * 60)
        print(f"{'Optimizer':<20} {'Loss':>10} {'Acc':>8} {'Grads':>10} {'DB Reach':>12}")
        print("-" * 60)
        for name, r in results.items():
            print(
                f"{name:<20} {r.final_loss:>10.4f} {r.final_accuracy:>7.2f}% "
                f"{r.gradient_count:>10} {r.database_reaches:>12}"
            )

        return results

    # def compare(
    #     self,
    #     optimizers: Dict[str, tuple],  # name -> (class, config_dict)
    # ) -> Dict[str, BenchmarkResult]:
    #     """
    #     Run benchmark for multiple optimizers and compare.
    #
    #     Args:
    #         optimizers: Dict mapping name to (optimizer_class, config_dict)
    #
    #     Returns:
    #         Dict mapping name to BenchmarkResult
    #     """
    #     results = {}
    #     for name, (cls, config) in optimizers.items():
    #         print(f"\n{'='*50}")
    #         print(f"Running: {name}")
    #         print("=" * 50)
    #         results[name] = self.run(cls, optimizer_name=name, **config)
    #
    #     # Print comparison
    #     print(f"\n{'='*60}")
    #     print("COMPARISON RESULTS")
    #     print("=" * 60)
    #     print(
    #         f"{'Optimizer':<20} {'Loss':>10} {'Acc':>8} {'Grads':>10} {'DB Reach':>12}"
    #     )
    #     print("-" * 60)
    #     for name, r in results.items():
    #         print(
    #             f"{name:<20} {r.final_loss:>10.4f} {r.final_accuracy:>7.2f}% "
    #             f"{r.gradient_count:>10} {r.database_reaches:>12}"
    #         )
    #
    #     return results
