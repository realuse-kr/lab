"""본문과 그림의 값을 모두 계산해 results.json에 쓴다."""
import json
import numpy as np
from i1_arx import N, TRUE, V_STD, a, clean_output, e_std, noise, prbs_input
from i1_models import color_noise, prediction_error, simulate
from prediction_error_i15 import prediction_errors

rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
lag1 = lambda x: float(np.dot(x[1:], x[:-1]) / np.dot(x, x))        # 이웃한 값의 상관
white = lambda seed, s: np.random.default_rng(seed).normal(0, s, N + 500)[500:]   # 잡음을 만든 e
u, SEED, C = prbs_input(), 5000, (1.0, -0.8)
y0 = clean_output(u)
R = {"true": TRUE.tolist(), "e_std": e_std((1.0,)), "count": N - 2}

# 1. ARX 모델의 가정에 맞는 데이터, 참 계수
y, e = y0 + noise(SEED, N), white(SEED, e_std((1.0,)))
err = prediction_errors(TRUE, u, y)
assert np.allclose(err[2:], prediction_error("ARX", TRUE, u, y), atol=1e-13)
x, v = err[2:], y - y0
a1, a2, b1, b2 = TRUE
R["hand"] = [{"k": k, "u1": u[k-1], "u2": u[k-2], "y1": y[k-1], "y2": y[k-2], "out_a1": -a1 * y[k-1], "out_a2": -a2 * y[k-2],
              "out": -a1 * y[k-1] - a2 * y[k-2], "inp": b1 * u[k-1] + b2 * u[k-2], "pred": y[k] - err[k], "y": y[k], "err": err[k], "e": e[k]} for k in (2, 3, 4)]
R["true_coef"] = {"max_diff_from_e": float(np.abs(x - e[2:]).max()), "rms": rms(x), "e_rms": rms(e[2:]), "mean": float(x.mean()), "abs_max": float(np.abs(x).max()),
                  "lag1": lag1(x), "e_lag1": lag1(e[2:]), "y_std": float(np.std(y)), "v_rms": rms(v[2:]), "v_lag1": lag1(v[2:]),
                  "previous_value_rms": rms(y[2:] - y[1:-1]), "simulation_rms": rms((y - simulate(TRUE, u))[2:])}

# 2. a1만 1% 바꾼 계수. err' = err + delta * y[k-1]
R["a1_changed"], series = {}, {}
for s in (0.99, 1.01):
    z = prediction_errors(TRUE * [s, 1, 1, 1], u, y)[2:]
    delta = (s - 1) * a1
    assert np.allclose(z, x + delta * y[1:-1], atol=1e-13)
    R["a1_changed"][str(s)] = {"a1": s * a1, "delta": delta, "rms": rms(z), "mean": float(z.mean()), "lag1": lag1(z), "added_rms": rms(delta * y[1:-1]),
                               "ms_err": rms(x)**2, "ms_added": rms(delta * y[1:-1])**2, "ms_cross": float(2 * delta * np.mean(x * y[1:-1])), "ms_total": rms(z)**2,
                               "samples_smaller_than_true": int(np.sum(np.abs(z) < np.abs(x)))}
    series[str(s)] = z.tolist()

# 3. 잡음을 새로 뽑은 데이터 500벌
rows = []
for seed in range(SEED, SEED + 500):
    yy = y0 + noise(seed, N)
    zz = [prediction_error("ARX", TRUE * [s, 1, 1, 1], u, yy) for s in (1.0, 0.99, 1.01)]
    rows.append([rms(q) for q in zz] + [lag1(q) for q in zz])
rows = np.array(rows)
R["repeat500"] = {"rms_mean": dict(zip(("1.0", "0.99", "1.01"), rows[:, :3].mean(0).tolist())), "rms_true_min_max": [rows[:, 0].min(), rows[:, 0].max()],
                  "rms_larger_than_true": {"0.99": int(np.sum(rows[:, 1] > rows[:, 0])), "1.01": int(np.sum(rows[:, 2] > rows[:, 0]))},
                  "lag1_min_max": {s: [rows[:, j].min(), rows[:, j].max()] for s, j in (("1.0", 3), ("0.99", 4), ("1.01", 5))}}

# 4. ARMAX 데이터, 참 계수. 첫 예측 오차의 앞 값 err[1]을 0으로 둔 영향
ym, em = y0 + noise(SEED, N, C), white(SEED, e_std(C))
xm = prediction_errors(TRUE, u, ym, C[1])
assert np.allclose(xm[2:], prediction_error("ARMAX", np.r_[TRUE, C[1]], u, ym), atol=1e-13)
d = xm - em
R["armax_start"] = {"e_std": e_std(C), "e1": em[1], "rows": [{"k": k, "err": xm[k], "e": em[k], "diff": d[k]} for k in (2, 3, 4, 5, 6, 12, 22)],
                    "ratio_min_max": [float(np.min(d[3:23] / d[2:22])), float(np.max(d[3:23] / d[2:22]))],
                    "rms_all": rms(xm[2:]), "e_rms_all": rms(em[2:]), "rms_from_k22": rms(xm[22:]), "e_rms_from_k22": rms(em[22:]),
                    "max_diff_from_k22": float(np.abs(d[22:]).max())}

# 5. 네 구조: 데이터를 만든 식과 같은 모델에 참 계수를 넣는다
cases = {"ARX": (noise(SEED, N), e_std((1.0,)), []), "ARMAX": (noise(SEED, N, C), e_std(C), [C[1]]),
         "OE": (noise(SEED, N, a), V_STD, []), "BJ": (color_noise(SEED, N), V_STD * np.sqrt(1 - 0.81), [-0.9])}
R["structures"] = {}
for kind, (vv, s, extra) in cases.items():
    q, ee = prediction_error(kind, np.r_[TRUE, extra], u, y0 + vv), white(SEED, s)[2:]
    R["structures"][kind] = {"e_std": s, "err_rms": rms(q), "e_rms": rms(ee), "max_diff": float(np.abs(q - ee).max()), "max_diff_after20": float(np.abs(q - ee)[20:].max())}

R["series"] = {"t": (np.arange(2, N) * 0.05).tolist(), "y": y[2:].tolist(), "pred": (y - err)[2:].tolist(), "err": x.tolist(), "y1": y[1:-1].tolist(), "err_099": series["0.99"]}
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for key, val in R.items():
    if key != "series":
        print(key, json.dumps(val, ensure_ascii=False))
