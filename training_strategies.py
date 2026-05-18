from enum import Enum


class PruningStrategy(Enum):
    RANDOM = "random"
    STATIC = "static"


class DataVolume(Enum):
    FULL = 1.0
    EIGHTY = 0.8
    SIXTY = 0.6
    FORTY = 0.4
    TWENTY = 0.2


class TestTrainSplits(Enum):
    TRAIN: float = 0.8
    TEST: float = 0.2


ARCHITECTURES = {
    "mlp_3": 3,
    "mlp_5": 5,
    "mlp_10": 10,
}

SEEDS = [42, 123, 456]
