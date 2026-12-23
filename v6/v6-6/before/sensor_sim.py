import numpy as np, os
import math
from typing import List, Optional

GAIN = 0.040
OFFSET = 0.500

np.random.seed(7)


def make_pressure(n):
    return np.random.randint(0, 21, n) * 5.0


def make_noise(n, sigma=0.020):
    return sigma * np.random.randn(n)


def measure(p, drift=0.0):
    l = len(p)
    warmup = make_noise(10)
    k = np.arange(1, l + 1)
    return GAIN * p + OFFSET + drift * k + make_noise(l)


def valid_mean(x, valid):
    return float(np.mean(x[valid == True]))


def dropout_rate(valid):
    return float(np.sum(valid == False)) / len(valid)


def describe(name: Optional[str], values: List[float]) -> str:
    if name == None:
        name = "unnamed"
    return "%s: n=%d mean=%.4f" % (name, len(values), sum(values) / len(values))
