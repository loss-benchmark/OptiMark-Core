"""MNIST-1D

License: Apache-2.0
Source: mnist1d package (Greydanus and Kobak 2024)
Size: 5 000 signals of length 40, 10 classes

The signals are generated with the default arguments of the package.
The train and test parts are joined.
"""

import numpy as np
from mnist1d.data import get_dataset_args, make_dataset


def prepare(cache):
    data = make_dataset(get_dataset_args())
    return np.concatenate([data["x"], data["x_test"]]), np.concatenate([data["y"], data["y_test"]])
