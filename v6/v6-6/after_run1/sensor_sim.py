import numpy as np

GAIN = 0.040
OFFSET = 0.500

_rng = np.random.default_rng(7)


def make_pressure(n):
    return _rng.integers(0, 21, n) * 5.0


def make_noise(n, sigma=0.020):
    return sigma * _rng.standard_normal(n)


def measure(p, drift=0.0):
    n = len(p)
    make_noise(10)  # warm-up samples, drawn and discarded
    k = np.arange(1, n + 1)
    return GAIN * p + OFFSET + drift * k + make_noise(n)


def valid_mean(x, valid):
    return float(np.mean(x[valid]))


def dropout_rate(valid):
    return float(np.sum(~valid)) / len(valid)


def describe(name: str | None, values: list[float]) -> str:
    if name is None:
        name = "unnamed"
    return f"{name}: n={len(values)} mean={sum(values) / len(values):.4f}"
