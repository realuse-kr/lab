"""본문과 그림의 값을 모두 계산해 results.json에 쓴다. 잡음 네 가지, 데이터 500벌씩."""
import json
import numpy as np
from i1_arx import N, TRUE, Ts, a, clean_output, e_std, noise, prbs_input
from i1_models import color_noise, estimate, prediction_error, simulate
from i1_orders import random_input
from predict_vs_simulate_i153 import predict_ahead, rms

M, REPEAT, S = 60, 500, 62                                          # 가장 긴 예측 간격, 반복 수, 비교 시작 k
NOISE = {"armax": lambda s: noise(s, N, [1, -0.8]), "ar1": lambda s: color_noise(s, N),
         "arx": lambda s: noise(s, N), "white": lambda s: noise(s, N, a)}
u, uv = prbs_input(), random_input(2, N)
y0, yv0 = clean_output(u), clean_output(uv)
total = lambda x: np.sqrt(np.mean(np.square(x), axis=0))            # 여러 벌의 RMS를 제곱 평균으로 모은다
def properties(t):
    """2차 모델의 고유 진동수, 감쇠비, 정상 상태 이득, 극점의 크기"""
    pole = np.roots(np.r_[1.0, t[:2]])[0]
    s = np.log(complex(pole)) / Ts
    return {"wn": float(abs(s)), "zeta": float(-s.real / abs(s)), "gain": float((t[2] + t[3]) / (1 + t[0] + t[1])), "pole": float(abs(pole))}


lag1 = lambda x: np.dot(x[1:], x[:-1]) / np.dot(x, x)               # 이웃한 값의 상관
R = {"true": TRUE.tolist(), "samples": N - S, "armax_e_std": float(e_std([1, -0.8])), "clean_std_train": float(y0.std()), "clean_std_val": float(yv0.std())}

for g, make in NOISE.items():
    D = {k: [] for k in ("arx", "arx_sim", "oe", "previous", "arx_model", "oe_model", "noise", "noise_lag1", "theta_arx", "theta_oe")}
    for i in range(REPEAT):
        y, v = y0 + make(5000 + i), make(6000 + i)
        yv = yv0 + v
        ta, to = estimate("ARX", u, y)[0], estimate("OE", u, y)[0]
        xa, xo = simulate(ta, uv), simulate(to, uv)
        D["arx"].append([rms(yv - predict_ahead(ta, uv, yv, m)) for m in range(1, M + 1)])
        D["arx_sim"].append(rms(yv - xa)); D["oe"].append(rms(yv - xo))
        D["previous"].append(rms(np.r_[0.0, yv[1:] - yv[:-1]]))     # 직전 측정값을 그대로 예측으로 쓴다
        D["arx_model"].append(rms(xa - yv0)); D["oe_model"].append(rms(xo - yv0)); D["noise"].append(rms(v))
        D["noise_lag1"].append(lag1(v[S:])); D["theta_arx"].append(ta); D["theta_oe"].append(to)
        assert np.allclose(prediction_error("ARX", ta, uv, yv), (yv - predict_ahead(ta, uv, yv, 1))[2:], atol=1e-12)
        assert np.allclose(prediction_error("OE", to, uv, yv), (yv - xo)[2:], atol=1e-12)
    D = {k: np.array(x) for k, x in D.items()}
    A, o = D["arx"], D["oe"]
    first = np.argmax(A > o[:, None], axis=1) + 1                   # ARX의 오차가 OE보다 커지는 첫 예측 간격
    first[~np.any(A > o[:, None], axis=1)] = 0                      # 60스텝까지 커지지 않으면 0
    R[g] = {"arx_ahead": total(A).tolist(), **{k: float(total(D[k])) for k in ("arx_sim", "oe", "previous", "arx_model", "oe_model", "noise")},
            "noise_lag1_mean": float(D["noise_lag1"].mean()),
            "arx1_smaller": int(np.sum(A[:, 0] < o)), "arx_sim_larger": int(np.sum(D["arx_sim"] > o)),
            "order_reversed": int(np.sum((A[:, 0] < o) & (D["arx_sim"] > o))),
            "arx_larger_count": {m: int(np.sum(A[:, m - 1] > o)) for m in (1, 2, 3, 4, 5, 10, 60)},
            "previous_larger_than_both": int(np.sum((D["previous"] > A[:, 0]) & (D["previous"] > o))),
            "first_exceed_count": {int(k): int(c) for k, c in zip(*np.unique(first, return_counts=True))},
            "theta_arx_mean": D["theta_arx"].mean(0).tolist(), "theta_oe_mean": D["theta_oe"].mean(0).tolist(),
            "one": {"arx_ahead": A[0].tolist(), **{k: float(D[k][0]) for k in ("arx_sim", "oe", "previous", "arx_model", "oe_model", "noise")},
                    "theta_arx": D["theta_arx"][0].tolist(), "theta_oe": D["theta_oe"][0].tolist()}}
    r = R[g]
    print(f"[{g}] ARX 1스텝 {r['arx_ahead'][0]:.4f} / 시뮬레이션 {r['arx_sim']:.4f} / OE {r['oe']:.4f} / 직전 측정값 {r['previous']:.4f}")
    print(f"   순서가 뒤집힌 횟수 {r['order_reversed']}, 1스텝에서 ARX가 작음 {r['arx1_smaller']}, 시뮬레이션에서 ARX가 큼 {r['arx_sim_larger']}, 직전 측정값이 둘보다 큼 {r['previous_larger_than_both']}")
    print(f"   예측 간격별로 ARX가 OE보다 큰 횟수 {r['arx_larger_count']}")
    print(f"   ARX가 OE를 처음 넘는 예측 간격별 횟수 {r['first_exceed_count']}")
    print(f"   잡음 없는 출력과의 차이 ARX {r['arx_model']:.4f}, OE {r['oe_model']:.4f} / 잡음 v의 RMS {r['noise']:.4f}, 이웃한 값의 상관 {r['noise_lag1_mean']:.3f}")

# 데이터 한 벌(armax, seed 5000과 6000): 같은 계수로 계산한 1스텝 앞 예측과 시뮬레이션
q = R["armax"]["one"]; yv = yv0 + NOISE["armax"](6000)
ta, to = np.array(q["theta_arx"]), np.array(q["theta_oe"])
one, xa, xo = predict_ahead(ta, uv, yv, 1), simulate(ta, uv), simulate(to, uv)
R["series"] = {"t": (0.05 * np.arange(N)).tolist(), "u": uv.tolist(), "y": yv.tolist(), "arx_one": one.tolist(), "arx_sim": xa.tolist(), "oe": xo.tolist()}
R["hand"] = []
for k in range(S, S + 3):
    inp = ta[2] * uv[k-1] + ta[3] * uv[k-2]
    R["hand"].append({"k": k, "u1": uv[k-1], "u2": uv[k-2], "y": yv[k], "y1": yv[k-1], "y2": yv[k-2], "x1": xa[k-1], "x2": xa[k-2],
                      "past_y": -ta[0] * yv[k-1] - ta[1] * yv[k-2], "past_x": -ta[0] * xa[k-1] - ta[1] * xa[k-2], "input": inp,
                      "one": one[k], "sim": xa[k], "err_one": yv[k] - one[k], "err_sim": yv[k] - xa[k], "oe": xo[k], "err_oe": yv[k] - xo[k], "clean": yv0[k]})
    h = R["hand"][-1]
    print(f"k = {k}: 측정 {h['y']:.4f} | 1스텝 앞 {h['one']:.4f} 오차 {h['err_one']:.4f} | 시뮬레이션 {h['sim']:.4f} 오차 {h['err_sim']:.4f}")
R["model"] = {"true": properties(TRUE), "ARX": properties(ta), "OE": properties(to)}
for name, x in R["model"].items():
    print(f"{name:4s} 고유 진동수 {x['wn']:.2f} rad/s, 감쇠비 {x['zeta']:.3f}, 정상 상태 이득 {x['gain']:.3f}, 극점의 크기 {x['pole']:.3f}")
print("seed 5000 계수  ARX", np.round(ta, 4), " OE", np.round(to, 4))
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
