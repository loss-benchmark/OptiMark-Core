import numpy as np

from benchmark_core.optimization_engine.evaluator import ModelEvaluator
from benchmark_core.optimization_engine.optimizer_protocols import NumpyBenchmarkOptimizer
from benchmark_core.seeding import resolve_optimizer_seed


class NumpyRandomSearch(NumpyBenchmarkOptimizer):
    """
    Baseline for the gradient-free methods: samples N(initial_params, sigma^2 I).
    Keeps the better of the sample and the incumbent, both scored on the step's batch. Adapts nothing.
    """

    def __init__(self, initial_params: np.ndarray, sigma: float = 0.1, **config):
        super().__init__(initial_params, **config)
        self.center = initial_params.copy()
        self.sigma = sigma
        self.rng = np.random.default_rng(resolve_optimizer_seed(config))

    def step(self, evaluator: ModelEvaluator) -> bool:
        candidate = self.center + self.sigma * self.rng.standard_normal(self.center.shape, dtype=self.center.dtype)
        if evaluator.evaluate(candidate) < evaluator.evaluate(self.params):
            self.params = candidate

        return False
