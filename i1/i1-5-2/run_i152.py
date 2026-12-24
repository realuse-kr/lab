"""I1-5.2 전체 계산. 본문과 그림에 쓴 값을 results.json에 저장한다."""
import json
import platform
import numpy as np
import scipy
from cost_i152 import cost, fit_oe
from i1_arx import N, TRUE, a, clean_output, least_squares, noise, p, prbs_input, regressors
from i1_models import prediction_error, simulate

np.set_printoptions(suppress=True)
L = lambda x: np.asarray(x, float).tolist()
u = prbs_input()
clean = clean_output(u)
R = {"versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}}

# 1. ARX 모델: V는 계수의 2차식
y = clean + noise(p["noise_first_seed"], N)
best = least_squares(u, y)
err = prediction_error("ARX", best, u, y)
M = len(err)
P, Y = regressors(u, y)
H = P.T @ P / M                                  # V = Vmin + d' H d, d는 최솟값에서 옮긴 양
Vmin = cost("ARX", best, u, y)


def refit(i, value):
    """i번 계수를 value로 고정하고 나머지 세 계수를 최소제곱으로 다시 구한다"""
    k = [j for j in range(4) if j != i]
    q = np.zeros(4)
    q[i] = value
    q[k] = np.linalg.lstsq(P[:, k], Y - P[:, i] * value, rcond=None)[0]
    return q


rng = np.random.default_rng(0)                   # 2차식인지 임의의 이동 1,000개로 확인
gap = max(abs(cost("ARX", best + d, u, y) - (Vmin + d @ H @ d)) for d in rng.normal(0, 0.1, (1000, 4)))
assert gap < 1e-12
shifts = {}
for d in (-0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04):
    q = refit(0, best[0] + d)
    shifts[f"{d:g}"] = {"fixed": cost("ARX", best + [d, 0, 0, 0], u, y), "refit": cost("ARX", q, u, y), "refit_theta": L(q)}
S = H[0, 0] - H[0, 1:] @ np.linalg.solve(H[1:, 1:], H[1:, 0])
slope = -np.linalg.solve(H[1:, 1:], H[1:, 0])
G = H[:2, :2] - H[:2, 2:] @ np.linalg.solve(H[2:, 2:], H[2:, :2])   # b1, b2를 다시 구할 때 a1, a2의 2차식
R["arx"] = {"theta": L(best), "true": L(TRUE), "count": M, "err_first3": L(err[:3]), "sq_first3": L(err[:3] ** 2),
            "sq_sum": float(np.sum(err**2)), "Vmin": Vmin, "Vtrue": cost("ARX", TRUE, u, y), "quadratic_gap": float(gap),
            "a1_curvature_fixed": H[0, 0], "a1_curvature_refit": float(S), "ratio": float(H[0, 0] / S),
            "a2_per_a1": float(slope[0]), "corr_y1_y2": float(np.corrcoef(P[:, 0], P[:, 1])[0, 1]),
            "mean_err_y1": float(np.mean(err * P[:, 0])), "a1_shift": shifts, "a1a2_matrix": L(G),
            "opposite_001": cost("ARX", best + [0.01, -0.01, 0, 0], u, y), "a2_001": cost("ARX", best + [0, 0.01, 0, 0], u, y)}

# 2. 잡음을 새로 뽑은 500벌의 추정값
T, D = [], []
for s in range(p["noise_first_seed"], p["noise_first_seed"] + p["repeats"]):
    yy = clean + noise(s, N)
    T.append(least_squares(u, yy))
    D.append(cost("ARX", TRUE, u, yy) - cost("ARX", T[-1], u, yy))
T = np.array(T)
R["repeat"] = {"a1_std": T[:, 0].std(ddof=1), "a2_std": T[:, 1].std(ddof=1), "a1_plus_a2_std": (T[:, 0] + T[:, 1]).std(ddof=1),
               "corr_a1_a2": float(np.corrcoef(T[:, 0], T[:, 1])[0, 1]), "Vtrue_minus_Vmin": [min(D), float(np.mean(D)), max(D)]}

# 3. OE 모델: 반복 계산
yw = clean + noise(p["noise_first_seed"], N, a)
path = fit_oe(u, yw)
oe = path[-1]
gain = lambda q: float((q[2] + q[3]) / (1 + q[0] + q[1]))
f1 = {f"{d:g}": {"V": cost("OE", oe + [d, 0, 0, 0], u, yw), "gain": gain(oe + [d, 0, 0, 0])} for d in (-0.02, -0.01, 0.0, 0.01, 0.02)}
start_arx = least_squares(u, yw)
R["oe"] = {"path": [{"theta": L(q), "V": cost("OE", q, u, yw)} for q in path], "f1_shift": f1,
           "Vtrue": cost("OE", TRUE, u, yw), "arx_V_of_start": cost("ARX", start_arx, u, yw)}

# 4. 그림에 쓰는 곡선
g = np.linspace(-0.04, 0.04, 161)
h = np.linspace(-0.02, 0.02, 161)
R["series"] = {"d_a1": L(g), "arx_fixed": [cost("ARX", best + [d, 0, 0, 0], u, y) for d in g],
               "arx_refit": [cost("ARX", refit(0, best[0] + d), u, y) for d in g],
               "d_f1": L(h), "oe_fixed": [cost("OE", oe + [d, 0, 0, 0], u, yw) for d in h]}
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

A = R["arx"]
print("ARX 추정값", np.round(best, 6), " 참 계수", np.round(TRUE, 6))
print("처음 세 예측 오차", np.round(err[:3], 5), " 제곱", np.round(err[:3] ** 2, 6), f" 제곱합 {A['sq_sum']:.6f}  개수 {M}")
print(f"Vmin {Vmin:.8f}  참 계수의 V {A['Vtrue']:.8f}  2차식과의 최대 차이 {gap:.1e}")
print(f"a1의 2차항 계수: 나머지 고정 {H[0, 0]:.4f}, 나머지 다시 추정 {S:.5f}, 비 {A['ratio']:.1f}")
print(f"a1을 1 키울 때 a2의 변화 {slope[0]:.4f}, y[k-1]과 y[k-2]의 상관계수 {A['corr_y1_y2']:.3f}")
for d, v in shifts.items():
    print(f"  a1 {float(d):+.2f}: 나머지 고정 V {v['fixed']:.6f}  다시 추정 V {v['refit']:.6f}  a2 {v['refit_theta'][1]:.4f}")
print(f"  a1 +0.01, a2 -0.01: V {A['opposite_001']:.6f}   a2만 +0.01: V {A['a2_001']:.6f}")
print("500벌:", {k: np.round(v, 7).tolist() for k, v in R["repeat"].items()})
for i, q in enumerate(R["oe"]["path"]):
    print(f"OE 반복 {i}: V {q['V']:.8f}  계수", np.round(q["theta"], 4))
for d, v in f1.items():
    print(f"  f1 {float(d):+.2f}: V {v['V']:.6f}  정상 상태의 값 {v['gain']:.3f}")
print(f"OE 참 계수의 V {R['oe']['Vtrue']:.6f}  시작값이 ARX 모델에서 갖는 V {R['oe']['arx_V_of_start']:.6f}")
for name, x0 in (("참 계수", TRUE), ("[0, 0, 0, 0]", np.zeros(4)), ("[-1, 0.3, 0.1, 0.1]", np.array([-1, 0.3, 0.1, 0.1]))):
    other = fit_oe(u, yw, x0)
    print(f"시작값 {name}: 반복 {len(other) - 1}번, 계수의 최대 차이 {np.max(np.abs(other[-1] - oe)):.1e}")
