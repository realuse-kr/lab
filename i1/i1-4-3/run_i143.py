"""I1-4.3 전체 계산: 한 번 추정과 분해, 세 잡음에서 500번 추정, 계단 응답, 시작값 확인, 4배 긴 데이터, d1을 고정한 추정."""
import json
import numpy as np
from bj_i143 import split
from i1_arx import N, TRUE, Ts, V_STD, clean_output, e_std, noise, p, prbs_input, a
from i1_models import color_noise, estimate, minimize_squares, prediction_error, simulate, stable

np.set_printoptions(suppress=True)
REP, S0 = p["repeats"], p["noise_first_seed"]
L = lambda x: np.asarray(x).tolist()
rms = lambda r, **k: np.sqrt(np.mean(np.square(r), **k))
lag1 = lambda r: float(r[1:] @ r[:-1] / (r @ r))
gain = lambda t: t[2:4].sum() / (1 + t[:2].sum())
u, unit = prbs_input(), np.r_[0.0, np.ones(100)]
y0, step0 = clean_output(u), simulate(TRUE, unit)
GEN = {"ar1": color_noise, "white": lambda s, n: noise(s, n, a), "arx": noise}
JOB = {"ar1": ("ARMAX", "OE", "BJ"), "white": ("OE", "BJ"), "arx": ("OE", "BJ")}
R = {"true": L(TRUE), "clean_std": float(y0.std()), "e_std": {"ar1": float(V_STD * np.sqrt(1 - 0.81)), "white": float(e_std(a)), "arx": float(e_std([1.0]))},
     "step_true": L(step0), "noise": {}}

# 1. 데이터 한 벌(seed 5000)의 추정과 분해
v0 = color_noise(S0, N)
y = y0 + v0
e = v0[2:] + -0.9 * v0[1:-1]
R["one"] = {"e_rms": float(rms(e)), "e_lag1": lag1(e), "v_std": float(v0.std()), "y": L(y), "y0": L(y0), "v_true": L(v0)}
for kind in ("OE", "BJ"):
    t = estimate(kind, u, y)[0]
    d1 = t[4] if kind == "BJ" else 0.0
    x, v, pred, err = split(t[:4], d1, u, y)
    assert np.allclose(err, prediction_error(kind, t, u, y))
    R["one"][kind] = dict(theta=L(t), x=L(x), v=L(v), pred=L(pred), err=L(err), rms=float(rms(err)), lag1=lag1(err), sim_rms=float(rms(v[2:])),
                          gain=float(gain(t)), step_rmse=float(rms(simulate(t[:4], unit) - step0)))
d1, s = R["one"]["BJ"]["theta"][4], R["one"]["BJ"]["rms"]
R["one"]["noise_model"] = dict(v_std=float(s / np.sqrt(1 - d1**2)), lag1=-d1, tau_s=float(-Ts / np.log(-d1)), tau_true_s=float(-Ts / np.log(0.9)))
print("한 벌:", {k: round(q, 4) for k, q in R["one"]["noise_model"].items()}, "e의 RMS와 이웃 상관", round(R["one"]["e_rms"], 4), round(R["one"]["e_lag1"], 3))

# 2. 500번 추정
FIT = {}
for g, fn in GEN.items():
    R["noise"][g] = {}
    data = [y0 + fn(S0 + i, N) for i in range(REP)]
    for kind in JOB[g]:
        T = FIT[g, kind] = np.array([estimate(kind, u, q)[0] for q in data])
        E = [prediction_error(kind, t, u, q) for t, q in zip(T, data)]
        S = np.array([simulate(t[:4], unit) for t in T]) - step0
        G, ac, sd = np.array([gain(t) for t in T]), [lag1(r) for r in E], T.std(0, ddof=1)
        d = R["noise"][g][kind] = dict(bias=L(T.mean(0)[:4] - TRUE), std=L(sd), se=L(sd / np.sqrt(REP)), pe_rms_mean=float(np.mean([rms(r) for r in E])),
            sim_rms_mean=float(np.mean([rms((q - simulate(t[:4], u))[2:]) for t, q in zip(T, data)])), lag1_mean=float(np.mean(ac)), lag1_range=[min(ac), max(ac)],
            step_rmse=float(rms(S)), step_rmse_k=L(rms(S, axis=0)), gain_mean=float(G.mean()), gain_std=float(G.std(ddof=1)))
        if T.shape[1] == 5:
            d.update(coef_mean=float(T[:, 4].mean()), coef_range=[float(T[:, 4].min()), float(T[:, 4].max())])
        print(f"{g:5s} {kind:5s} 편향 {np.round(d['bias'], 5)} 표준편차 {np.round(d['std'], 4)} 표준오차 {np.round(d['se'], 5)}")
        print(f"      예측 오차 RMS {d['pe_rms_mean']:.4f}, 시뮬레이션 오차 RMS {d['sim_rms_mean']:.4f}, 이웃 상관 {d['lag1_mean']:.3f}, 계단 응답 오차 {d['step_rmse']:.4f},"
              f" 정상 상태 값의 표준편차 {d['gain_std']:.4f}", f"잡음 계수 평균 {d['coef_mean']:.4f}" if T.shape[1] == 5 else "")
    A, B = FIT[g, "OE"], FIT[g, "BJ"]
    err = lambda T: np.array([rms(simulate(t[:4], unit) - step0) for t in T])
    c = R["noise"][g]["bj_closer"] = dict(f1=int(np.sum(abs(B[:, 0] - TRUE[0]) < abs(A[:, 0] - TRUE[0]))), step=int(np.sum(err(B) < err(A))))
    print(f"{g:5s} 500벌 중 BJ가 참값에 더 가까운 경우: f1 {c['f1']}, 계단 응답 {c['step']}")

# 3. 참 계수에서 시작해도 제곱합이 더 작아지지 않는지 (ar1)
drop = {}
for kind in ("OE", "BJ"):
    cost = lambda t, q: np.sum(prediction_error(kind, t, u, q) ** 2)
    drop[kind] = float(max(1 - cost(estimate(kind, u, q, start=TRUE)[0], q) / cost(t, q)
                           for t, q in zip(FIT["ar1", kind], (y0 + color_noise(S0 + i, N) for i in range(REP)))))
R["start_true_max_drop"] = drop
print("참 계수에서 시작했을 때 제곱합이 작아진 비율의 최댓값", {k: f"{q:.1e}" for k, q in drop.items()})

# 4. 4배 긴 데이터(2032샘플)에서 BJ 추정
R["long"] = {}
uL = prbs_input(4)
yL = clean_output(uL)
for g, d_true in (("ar1", -0.9), ("white", 0.0)):
    T = np.array([estimate("BJ", uL, yL + GEN[g](S0 + i, 4 * N))[0] for i in range(REP)])
    bias, se = T.mean(0) - np.r_[TRUE, d_true], T.std(0, ddof=1) / np.sqrt(REP)
    R["long"][g] = dict(bias=L(bias), se=L(se), std=L(se * np.sqrt(REP)))
    print(f"2032샘플 {g:5s} BJ 편향(마지막은 d1) {np.round(bias, 5)} 표준오차 {np.round(se, 5)}")

# 5. arx 잡음 데이터에서 d1을 한 값으로 고정하고 플랜트 계수만 추정
def fixed(d1, q):
    f = lambda x: prediction_error("BJ", np.r_[x, d1], u, q) if stable(x) else np.full(N - 2, 1e3)
    return minimize_squares(f, estimate("ARX", u, q)[0], x_scale=[1, 1, 0.1, 0.1]).x

data, R["fixed_d1"] = [y0 + noise(S0 + i, N) for i in range(REP)], []
for d1 in (0.0, -0.5, -0.8, -0.9, -0.97):
    T = np.array([fixed(d1, q) for q in data])
    r = dict(d1=d1, f1_std=float(T[:, 0].std(ddof=1)), gain_std=float(np.std([gain(t) for t in T], ddof=1)), step_rmse=float(rms(np.array([simulate(t, unit) for t in T]) - step0)))
    R["fixed_d1"].append(r)
    print(f"arx 데이터, d1을 {d1}로 고정: f1의 표준편차 {r['f1_std']:.4f}, 정상 상태 값의 표준편차 {r['gain_std']:.4f}, 계단 응답 오차 {r['step_rmse']:.4f}")
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1)
