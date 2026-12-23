import numpy as np
from sensor_sim import *
from estimator import fit, rls, same_length_pairs, safe_ratio, to_kpa
import json, sys


def run():
    p = make_pressure(400)
    v = measure(p, drift=0.00005)
    valid = np.abs(v - np.median(v)) < 1.4
    x = fit(p, v)
    first = rls(p[:200], v[:200], lam=0.99)
    second = rls(p[200:], v[200:], lam=0.99)
    est = to_kpa(v, x)
    pairs = same_length_pairs(p[:5], est)
    result = {
        "gain": x[0], "offset": x[1],
        "rls_first": list(first), "rls_second": list(second),
        "mean_valid": valid_mean(v, valid), "dropout": dropout_rate(valid),
        "rms_kpa": math.sqrt(np.mean((est - p) ** 2)),
        "ratio": safe_ratio(1.0, 0),
        "pairs": pairs,
        "text": describe(None, list(v[:20])),
    }
    return result


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: (v if isinstance(v, (str, list)) else float(v)) for k, v in r.items()}, indent=1, default=float))
