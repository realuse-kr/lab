import json
import math

import numpy as np

from estimator import fit, rls, safe_ratio, same_length_pairs, to_kpa
from sensor_sim import describe, dropout_rate, make_pressure, measure, valid_mean


def run():
    p = make_pressure(400)
    v = measure(p, drift=0.00005)
    valid = np.abs(v - np.median(v)) < 1.4
    x = fit(p, v)
    first = rls(p[:200], v[:200], lam=0.99)
    second = rls(p[200:], v[200:], lam=0.99)
    est = to_kpa(v, x)
    pairs = same_length_pairs(p[:5], est)
    return {
        "gain": x[0], "offset": x[1],
        "rls_first": list(first), "rls_second": list(second),
        "mean_valid": valid_mean(v, valid), "dropout": dropout_rate(valid),
        "rms_kpa": math.sqrt(np.mean((est - p) ** 2)),
        "ratio": safe_ratio(1.0, 0),
        "pairs": pairs,
        "text": describe(None, list(v[:20])),
    }


if __name__ == "__main__":
    r = run()
    out = {k: (v if isinstance(v, (str, list)) else float(v)) for k, v in r.items()}
    print(json.dumps(out, indent=1, default=float))
