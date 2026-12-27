import numpy as np

from benchmark_core.optimization_engine.evaluator import ModelEvaluator
from benchmark_core.optimization_engine.optimizer_protocols import NumpyBenchmarkOptimizer
from benchmark_core.seeding import resolve_optimizer_seed


class NumpyOpenAIES(NumpyBenchmarkOptimizer):
    """
    OpenAI-ES (Salimans et al., 2017): mirrored sampling, centered ranks, Adam on the estimate.
    Update as in the reference implementation, not the plain gradient ascent of Algorithm 1.

    https://arxiv.org/abs/1703.03864
    """

    def __init__(
        self,
        initial_params: np.ndarray,
        pop_size: int = 50,
        sigma: float = 0.02,
        lr: float = 0.01,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.005,
        **config,
    ):
        super().__init__(initial_params, **config)
        if pop_size < 2 or pop_size % 2:
            raise ValueError("OpenAI-ES evaluates mirrored pairs, pop_size must be even and >= 2")
        self.pairs = pop_size // 2
        self.sigma = sigma
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.dim = len(initial_params)
        self.rng = np.random.default_rng(resolve_optimizer_seed(config))

        self.m = np.zeros_like(initial_params)
        self.v = np.zeros_like(initial_params)
        self.t = 0

    @staticmethod
    def _centered_ranks(x: np.ndarray) -> np.ndarray:
        ranks = np.empty(x.size, dtype=np.float64)
        ranks[x.ravel().argsort()] = np.arange(x.size, dtype=np.float64)
        return (ranks / (x.size - 1) - 0.5).reshape(x.shape)

    def step(self, evaluator: ModelEvaluator) -> bool:
        noise = self.rng.standard_normal((self.pairs, self.dim), dtype=self.params.dtype)

        returns = np.empty((self.pairs, 2))
        for i in range(self.pairs):
            returns[i, 0] = -evaluator.evaluate(self.params + self.sigma * noise[i])
            returns[i, 1] = -evaluator.evaluate(self.params - self.sigma * noise[i])
        returns[np.isnan(returns)] = -np.inf

        ranks = self._centered_ranks(returns)
        weights = (ranks[:, 0] - ranks[:, 1]).astype(self.params.dtype)
        grad = weights @ noise / returns.size

        self.t += 1
        g = -grad + self.weight_decay * self.params
        a = self.lr * (1 - self.beta2**self.t) ** 0.5 / (1 - self.beta1**self.t)
        self.m = self.beta1 * self.m + (1 - self.beta1) * g
        self.v = self.beta2 * self.v + (1 - self.beta2) * (g * g)
        self.params = self.params - a * self.m / (np.sqrt(self.v) + self.eps)

        return False
