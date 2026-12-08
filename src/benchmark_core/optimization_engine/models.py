from enum import Enum


class Operation(Enum):
    GRAD = 0
    LOSS = 1
    LOSS_GRAD = 2
    CONVERGED = 3
    ERROR = 4
    STEP_END = 5  # sent by the worker after every step; the runner then moves to the next batch


class OperationResponse(Enum):
    OK = 0
    STOP = 1
