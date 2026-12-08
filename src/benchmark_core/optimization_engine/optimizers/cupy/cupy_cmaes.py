import math
from collections import deque

import cupy as cp

from benchmark_core.optimization_engine.evaluator import ModelEvaluator
from benchmark_core.optimization_engine.optimizer_protocols import CupyBenchmarkOptimizer
from benchmark_core.seeding import resolve_optimizer_seed


class CupyCMAES(CupyBenchmarkOptimizer):
    """Custom GPU-native CMA-ES optimizer supporting full-covariance and diagonal (sep-CMA-ES) modes."""

    def __init__(
        self,
        initial_params: cp.ndarray,
        sigma: float = 0.5,
        population_size: int | None = None,
        diagonal: bool | None = None,
        tolx: float = 1e-12,
        tolfun: float = 1e-12,
        **config,
    ):
        super().__init__(initial_params, **config)

        init = cp.asarray(initial_params).ravel()
        self._param_dtype = init.dtype
        self.dim = int(init.size)
        if self.dim < 1:
            raise ValueError("initial_params must contain at least one element")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")

        self.seed = resolve_optimizer_seed(config)
        self.rng = cp.random.default_rng(self.seed)

        cma_options = config.get("cma_options") or {}
        self.diagonal = (
            bool(diagonal) if diagonal is not None else bool(cma_options.get("CMA_diagonal", self.dim > 1000))
        )
        pop = population_size if population_size is not None else cma_options.get("popsize")
        self.lambda_ = max(4, int(pop)) if pop is not None else max(4, 4 + int(3 * math.log(self.dim)))
        self.mu = max(1, self.lambda_ // 2)

        # Positive log-weights (Hansen 2016)
        raw_w = cp.log((self.lambda_ + 1.0) / 2.0) - cp.log(cp.arange(1, self.mu + 1, dtype=cp.float64))
        self.weights = raw_w / cp.sum(raw_w)
        self.mu_eff = float(1.0 / cp.sum(self.weights * self.weights))

        # Strategy parameters (Hansen 2016 Table 1)
        n = float(self.dim)
        self.c_sigma = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.c_sigma
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
        self.c_c = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)

        c1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        c_mu = min(
            1.0 - c1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff),
        )
        if self.diagonal:
            # Ros & Hansen (2008) sep-CMA-ES learning-rate scaling
            sep_scale = (n + 2.0) / 3.0
            self.c_1 = min(1.0, c1 * sep_scale)
            self.c_mu = min(1.0 - self.c_1, c_mu * sep_scale)
        else:
            self.c_1 = c1
            self.c_mu = c_mu
            self._eigen_interval = max(1, int(1.0 / ((self.c_1 + self.c_mu) * n * 10.0)))

        # Internal state in float64 for numerical stability
        self.mean = init.astype(cp.float64, copy=True)
        self.sigma = float(sigma)
        self.p_sigma = cp.zeros(self.dim, dtype=cp.float64)
        self.p_c = cp.zeros(self.dim, dtype=cp.float64)
        self.D = cp.ones(self.dim, dtype=cp.float64)

        if not self.diagonal:
            self.C = cp.eye(self.dim, dtype=cp.float64)
            self.B = cp.eye(self.dim, dtype=cp.float64)
            self.invsqrtC = cp.eye(self.dim, dtype=cp.float64)
            self._last_eigen_gen = 0

        self.generation = 0
        self.tolx = float(tolx)
        self.tolfun = float(tolfun)
        self._hist_len = 10 + int(math.ceil(30.0 * n / self.lambda_))
        self._best_history: deque[float] = deque(maxlen=self._hist_len)
        self.best_loss = float("inf")
        self.best_params = init.copy()
        self.params = init.copy()

    def step(self, evaluator: ModelEvaluator) -> bool:
        z = self.rng.standard_normal((self.lambda_, self.dim), dtype=cp.float64)
        if self.diagonal:
            y = z * self.D
        else:
            y = (z * self.D) @ self.B.T

        x = self.mean + self.sigma * y
        x_eval = x.astype(self._param_dtype, copy=False)

        losses: list[float] = []
        for i in range(self.lambda_):
            val = float(evaluator.evaluate(x_eval[i]))
            if math.isfinite(val):
                losses.append(val)
                if val < self.best_loss:
                    self.best_loss = val
                    self.best_params = x_eval[i].copy()
            else:
                losses.append(float("inf"))

        losses_gpu = cp.asarray(losses, dtype=cp.float64)
        order = cp.argsort(losses_gpu)
        sel = order[: self.mu]

        y_sel = y[sel]
        y_w = cp.sum(self.weights[:, None] * y_sel, axis=0)
        self.mean = self.mean + self.sigma * y_w
        # For logging and statistic purposes only (best average, not luckiest batch)
        self.params = self.mean.astype(self._param_dtype, copy=True)
        self.generation += 1

        invsqrt_y_w = (y_w / self.D) if self.diagonal else (self.invsqrtC @ y_w)
        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff
        ) * invsqrt_y_w
        ps_norm = float(cp.sqrt(cp.sum(self.p_sigma * self.p_sigma)))
        step_exp = max(-20.0, min(20.0, (self.c_sigma / self.d_sigma) * (ps_norm / self.chi_n - 1.0)))
        self.sigma *= math.exp(step_exp)

        denom = math.sqrt(1.0 - (1.0 - self.c_sigma) ** (2 * self.generation))
        h_sigma = 1.0 if (ps_norm / denom) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n else 0.0
        self.p_c = (1.0 - self.c_c) * self.p_c + h_sigma * math.sqrt(self.c_c * (2.0 - self.c_c) * self.mu_eff) * y_w
        delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c)

        decay = 1.0 - self.c_1 - self.c_mu + self.c_1 * delta_h
        if self.diagonal:
            d_sq = (
                decay * (self.D * self.D)
                + self.c_1 * (self.p_c * self.p_c)
                + self.c_mu * cp.sum(self.weights[:, None] * (y_sel * y_sel), axis=0)
            )
            self.D = cp.sqrt(cp.maximum(d_sq, 1e-30))
        else:
            rank_mu = (y_sel * self.weights[:, None]).T @ y_sel
            self.C = decay * self.C + self.c_1 * cp.outer(self.p_c, self.p_c) + self.c_mu * rank_mu
            self.C = 0.5 * (self.C + self.C.T)
            if self.generation - self._last_eigen_gen >= self._eigen_interval:
                eigvals, self.B = cp.linalg.eigh(self.C)
                self.D = cp.sqrt(cp.maximum(eigvals, 1e-30))
                self.invsqrtC = (self.B * (1.0 / self.D)) @ self.B.T
                self._last_eigen_gen = self.generation

        min_loss = min(losses)
        self._best_history.append(min_loss)

        if not math.isfinite(self.sigma) or self.sigma < 1e-15:
            return True
        if self.sigma * max(float(cp.max(cp.abs(self.p_c))), float(cp.max(self.D))) < self.tolx:
            return True
        if float(cp.max(self.D)) > 1e7 * float(cp.min(self.D)):
            return True
        if (
            len(self._best_history) == self._hist_len
            and all(math.isfinite(v) for v in self._best_history)
            and all(math.isfinite(v) for v in losses)
            and (max(self._best_history) - min(self._best_history)) < self.tolfun
            and (max(losses) - min_loss) < self.tolfun
        ):
            return True

        return False
