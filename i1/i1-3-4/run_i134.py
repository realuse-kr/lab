"""I1-3.4 전체 계산: 편향, 표준편차, 표준오차, 이론값, 잡음의 크기. results.json을 만든다."""
import json
import numpy as np
from i1_arx import N, TRUE, Ts, V_STD, a, b, clean_output, e_std, least_squares, noise, prbs_input
from scipy.signal import lfilter

C1 = (-0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8)
NAMES = ("a1", "a2", "b1", "b2")


def estimates(c1, periods, first_seed, repeats):
    u = prbs_input(periods); y0 = clean_output(u)
    return np.array([least_squares(u, y0 + noise(first_seed + i, len(u), (1.0, c1))) for i in range(repeats)])


def summary(T):
    std = T.std(axis=0, ddof=1); se = std / np.sqrt(len(T)); bias = T.mean(axis=0) - TRUE
    return {"mean": T.mean(axis=0).tolist(), "bias": bias.tolist(), "std": std.tolist(), "se": se.tolist(), "bias_over_se": (bias / se).tolist()}


def autocov(c1, s_e):
    """v의 자기공분산. 지연 0과 1"""
    h = lfilter((1.0, c1), a, np.eye(1, 4000)[0])
    return s_e**2 * np.array([h @ h, h[1:] @ h[:-1]])


# 정상 상태의 한 주기에서 구한 설명 변수의 제곱·곱 평균 (잡음이 없는 부분)
_u = prbs_input(3); _y = clean_output(_u)
F = np.column_stack([-_y[2*N-1:3*N-1], -_y[2*N-2:3*N-2], _u[2*N-1:3*N-1], _u[2*N-2:3*N-2]])
R0 = F.T @ F / N


def theory(c1, s_e=None):
    """bias = R^-1 E[φ ε]. ε는 e[k-1]까지만 포함하므로 -y[k-1]과만 상관이 있다"""
    s_e = e_std((1.0, c1)) if s_e is None else s_e
    g0, g1 = autocov(c1, s_e); R = R0.copy()
    R[:2, :2] += [[g0, g1], [g1, g0]]
    return np.linalg.solve(R, [0.0 - c1 * s_e**2, 0, 0, 0]), R


def response(t):
    """추정한 극점에서 구한 연속 시간 고유 진동수와 감쇠비, 계단 응답의 최댓값/정상 상태 값"""
    s = np.log(np.roots([1, t[0], t[1]]).astype(complex)[0]) / Ts
    y = lfilter([0, t[2], t[3]], [1, t[0], t[1]], np.ones(400))
    return {"wn": abs(s), "zeta": -s.real / abs(s), "peak_ratio": float(y.max() / y[-1]), "gain": float((t[2] + t[3]) / (1 + t[0] + t[1]))}


out = {"true": TRUE.tolist(), "true_response": response(TRUE), "clean_std": float(clean_output(prbs_input()).std()), "c1": {}}
print(f"{'c1':>5} {'ε 이웃 상관':>8} {'e 표준편차':>8} {'-c1σe²':>10}  이론 편향(a1 a2 b1 b2)")
for c1 in C1:
    s_e = e_std((1.0, c1)); th, R = theory(c1)
    d = {"rho1_eps": c1 / (1 + c1**2), "e_std": s_e, "v_over_e": V_STD / s_e, "cross": 0.0 - c1 * s_e**2, "theory_bias": th.tolist(), "Rinv": np.linalg.inv(R)[:, 0].tolist(),
         "corr_y1_y2": R[0, 1] / R[0, 0], "theory_response": response(TRUE + th)}
    for periods in (1, 10):
        T = estimates(c1, periods, 5000, 500); d[f"N{N*periods}"] = summary(T)
        d[f"N{N*periods}"]["first"] = T[0].tolist()
        if c1 in (-0.8, -0.5, 0.0):             # 분포 그림에 쓰는 값
            d[f"N{N*periods}"]["a1_all"] = np.round(T[:, 0], 6).tolist()
    d["std_ratio"] = (np.array(d["N508"]["std"]) / d["N5080"]["std"]).tolist()
    out["c1"][f"{c1:g}"] = d
    print(f"{c1:5.1f} {d['rho1_eps']:10.3f} {s_e:10.4f} {d['cross']:11.3e} ", *(f"{x:9.5f}" for x in np.round(th, 5) + 0.0))

for n in ("N508", "N5080"):
    print(f"\n{n[1:]}샘플, 500번: 편향 / 표준편차 / 평균의 표준오차")
    for c1, d in out["c1"].items():
        print(f"{c1:>5}", *(f"{m} {d[n]['bias'][i]:8.5f}/{d[n]['std'][i]:.5f}/{d[n]['se'][i]:.5f}" for i, m in enumerate(NAMES)))

print("\nc1 = 0에서 seed 10000부터 새로 뽑아 더 많이 반복: a1과 a2의 편향 / 표준오차")
out["c1_zero_more"] = {}
for periods, repeats in ((1, 50000), (10, 5000)):
    s = summary(estimates(0.0, periods, 10000, repeats)); out["c1_zero_more"][f"N{N*periods}"] = {"repeats": repeats, **s}
    print(f"{N * periods}샘플 {repeats}번", *(f"{s['bias'][i]:9.6f}/{s['se'][i]:.6f}" for i in (0, 1)))

# e의 표준편차가 달라지는 까닭: C = 1일 때 v의 자기공분산(e의 분산 1)으로 계산한다
g0, g1 = autocov(0.0, 1.0)
out["unit"] = {"g0": g0, "g1": g1, "rho1": g1 / g0, "v_over_e": {f"{c}": float(np.sqrt((1 + c*c) * g0 + 2*c*g1)) for c in (-0.8, 0.8)}}
print("\nC = 1인 v의 이웃 상관계수", round(g1 / g0, 4), " v/e 표준편차의 비", {k: round(v, 3) for k, v in out["unit"]["v_over_e"].items()})

# e의 표준편차를 c1 = 0일 때의 값으로 고정하면 (v의 표준편차는 달라진다)
s0 = e_std((1.0,)); out["fixed_e"] = {}
for c in (-0.8, 0.8):
    out["fixed_e"][f"{c}"] = {"bias": theory(c, s0)[0].tolist(), "v_std": float(np.sqrt(autocov(c, s0)[0])), "Rinv": np.linalg.inv(theory(c, s0)[1])[0, 0]}
    print(f"e의 표준편차 {s0:.4f}로 고정, c1 = {c}: v의 표준편차 {out['fixed_e'][f'{c}']['v_std']:.4f}, 이론 편향", np.round(out["fixed_e"][f"{c}"]["bias"], 5))

grid = np.round(np.linspace(-0.8, 0.8, 81), 4)
out["curve"] = {"c1": grid.tolist(), "a1_bias": [float(theory(c)[0][0]) for c in grid], "e_std": [e_std((1.0, c)) for c in grid]}
print("\n모델의 특성(이론 편향을 더한 계수)", {k: {m: round(float(v), 4) for m, v in response(TRUE + theory(k)[0]).items()} for k in (-0.8, 0.0, 0.8)})
json.dump(out, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
