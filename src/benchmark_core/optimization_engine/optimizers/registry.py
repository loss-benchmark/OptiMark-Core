from benchmark_core.optimization_engine.optimizers.numpy.numpy_adam import NumpyAdam
from benchmark_core.optimization_engine.optimizers.numpy.numpy_adamw import NumpyAdamW
from benchmark_core.optimization_engine.optimizers.numpy.numpy_cmaes import NumpyCMAES
from benchmark_core.optimization_engine.optimizers.numpy.numpy_des import NumpyDES
from benchmark_core.optimization_engine.optimizers.numpy.numpy_differential_evolution import (
    NumpyDifferentialEvolution,
)
from benchmark_core.optimization_engine.optimizers.numpy.numpy_cso import NumpyCSO
from benchmark_core.optimization_engine.optimizers.numpy.numpy_lion import NumpyLion
from benchmark_core.optimization_engine.optimizers.numpy.numpy_openai_es import NumpyOpenAIES
from benchmark_core.optimization_engine.optimizers.numpy.numpy_random_search import NumpyRandomSearch
from benchmark_core.optimization_engine.optimizers.numpy.numpy_rmsprop import NumpyRMSProp
from benchmark_core.optimization_engine.optimizers.numpy.numpy_sgd import NumpySGD
from benchmark_core.optimization_engine.optimizers.numpy.numpy_shade import NumpySHADE

BUILTIN_OPTIMIZERS = {
    "numpy_adam": (NumpyAdam, {"lr": 0.001}),
    "numpy_adamw": (NumpyAdamW, {"lr": 0.001, "weight_decay": 0.01}),
    "numpy_lion": (NumpyLion, {"lr": 1e-4, "weight_decay": 0.01}),
    "numpy_rmsprop": (NumpyRMSProp, {"lr": 0.001, "alpha": 0.99}),
    "numpy_sgd": (NumpySGD, {"lr": 0.01}),
    "numpy_sgd_momentum": (NumpySGD, {"lr": 0.01, "momentum": 0.9}),
    "numpy_cma-es": (NumpyCMAES, {"sigma": 0.1}),
    "numpy_de": (NumpyDifferentialEvolution, {"pop_size": 10, "F": 0.8, "CR": 0.7}),
    "numpy_des": (NumpyDES, {"pop_size": 20, "sigma": 0.5}),
    "numpy_shade": (NumpySHADE, {"pop_size": 100, "memory_size": 100}),
    "numpy_cso": (NumpyCSO, {"pop_size": 200}),
    "numpy_openai-es": (NumpyOpenAIES, {"pop_size": 50, "sigma": 0.02, "lr": 0.01, "weight_decay": 0.005}),
    "numpy_random_search": (NumpyRandomSearch, {"sigma": 0.1}),
}

# Every CuPy optimizer needs a CuPy build matching the host's CUDA toolkit. On a
# host without one the NumPy entries above are the whole registry: the
# unprefixed names stay absent rather than resolving to a different backend,
# because which backend produced a number is part of the measurement.
try:
    from benchmark_core.optimization_engine.optimizers.cupy.cupy_adam import CupyAdam
    from benchmark_core.optimization_engine.optimizers.cupy.cupy_adamw import CupyAdamW
    from benchmark_core.optimization_engine.optimizers.cupy.cupy_cmaes import CupyCMAES
    from benchmark_core.optimization_engine.optimizers.cupy.cupy_des import CupyDES
    from benchmark_core.optimization_engine.optimizers.cupy.cupy_differential_evolution import (
        CupyDifferentialEvolution,
    )
    from benchmark_core.optimization_engine.optimizers.cupy.cupy_lion import CupyLion
    from benchmark_core.optimization_engine.optimizers.cupy.cupy_openai_es import CupyOpenAIES
    from benchmark_core.optimization_engine.optimizers.cupy.cupy_rmsprop import CupyRMSProp
    from benchmark_core.optimization_engine.optimizers.cupy.cupy_sgd import CupySGD
except ImportError:
    pass
else:
    BUILTIN_OPTIMIZERS.update(
        {
            "adam": (CupyAdam, {"lr": 0.001}),
            "adamw": (CupyAdamW, {"lr": 0.001, "weight_decay": 0.01}),
            "lion": (CupyLion, {"lr": 1e-4, "weight_decay": 0.01}),
            "rmsprop": (CupyRMSProp, {"lr": 0.001, "alpha": 0.99}),
            "sgd": (CupySGD, {"lr": 0.01}),
            "sgd_momentum": (CupySGD, {"lr": 0.01, "momentum": 0.9}),
            "cma-es": (CupyCMAES, {"sigma": 0.1}),
            "de": (CupyDifferentialEvolution, {"pop_size": 10, "F": 0.8, "CR": 0.7}),
            "des": (CupyDES, {"pop_size": 20, "sigma": 0.5}),
            "openai-es": (CupyOpenAIES, {"pop_size": 50, "sigma": 0.02, "lr": 0.01, "weight_decay": 0.005}),
        }
    )
