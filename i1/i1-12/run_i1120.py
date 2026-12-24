"""I1-12 전체 계산. 데이터 길이별 500벌 추정의 표준편차, 치우침, 범위와 흩어짐이 줄어드는 비율."""
import json
import numpy as np
from i1_arx import TRUE, clean_output, e_std, noise, regressors
from i1_orders import random_input
from length_i1120 import LENGTHS, SEEDS, estimates

L = lambda x: np.asarray(x, float).tolist()
TH = 0.01 * abs(TRUE[0])                                    # a1 참값의 1%
R = {"names": ["a1", "a2", "b1", "b2"], "true": L(TRUE), "e_std": float(e_std((1.0,))), "sets": len(SEEDS),
     "a1_threshold_1pct": float(TH), "lengths": list(LENGTHS)}

for n in LENGTHS:
    T = estimates(n)
    std = T.std(axis=0, ddof=1)
    bias = T.mean(axis=0) - TRUE
    u = random_input(1, n)
    y0 = clean_output(u)
    # 추정 오차 = (ΦᵀΦ/식의 수)⁻¹ × (Φᵀe/식의 수). 참 계수를 넣은 식의 나머지는 백색잡음 e이다
    Rm, m, gap = [], [], 0.0
    for s, t in zip(SEEDS, T):
        P, Y = regressors(u, y0 + noise(s, n))
        e = Y - P @ TRUE
        Rm.append(P.T @ P / len(Y))
        m.append(P.T @ e / len(Y))
        gap = max(gap, float(np.max(np.abs(np.linalg.solve(Rm[-1], m[-1]) - (t - TRUE)))))
    Rm, m = np.array(Rm), np.array(m)
    R[str(n)] = {"equations": n - 2, "mean": L(T.mean(axis=0)), "std": L(std), "bias": L(bias),
                 "bias_over_std": L(bias / std), "std_error_of_mean": L(std / np.sqrt(len(SEEDS))),
                 "bias_over_std_error": L(bias / (std / np.sqrt(len(SEEDS)))),
                 "std_x_sqrt_n": L(std * np.sqrt(n)), "std_x_sqrt_equations": L(std * np.sqrt(n - 2)),
                 "a1_min": float(T[:, 0].min()), "a1_max": float(T[:, 0].max()),
                 "a1_outside_1pct": int(np.sum(np.abs(T[:, 0] - TRUE[0]) > TH)),
                 "a1_values": L(T[:, 0]),
                 "R_a1_mean": float(Rm[:, 0, 0].mean()), "R_a1_min": float(Rm[:, 0, 0].min()),
                 "R_a1_max": float(Rm[:, 0, 0].max()),                # R의 (1,1) 원소 = y[k-1]²의 평균
                 "m_std": L(m.std(axis=0, ddof=1)), "decomposition_max_difference": gap}

# 길이가 늘 때 표준편차가 줄어든 비율과 √(길이 비)
R["ratios"] = []
for n1, n2 in zip(LENGTHS[:-1], LENGTHS[1:]):
    s1, s2 = np.array(R[str(n1)]["std"]), np.array(R[str(n2)]["std"])
    R["ratios"].append({"from": n1, "to": n2, "length_ratio": n2 / n1, "sqrt_length_ratio": float(np.sqrt(n2 / n1)),
                        "std_ratio": L(s1 / s2)})
c = np.array([R[str(n)]["std_x_sqrt_n"] for n in LENGTHS])
R["std_x_sqrt_n_min"], R["std_x_sqrt_n_max"], R["std_x_sqrt_n_max_over_min"] = L(c.min(0)), L(c.max(0)), L(c.max(0) / c.min(0))
R["std_64_over_2032"] = L(np.array(R["64"]["std"]) / np.array(R["2032"]["std"]))
R["sqrt_2032_over_64"] = float(np.sqrt(2032 / 64))
R["m_std_64_over_2032"] = L(np.array(R["64"]["m_std"]) / np.array(R["2032"]["m_std"]))
R["abs_bias_over_std_max"] = float(max(max(abs(x) for x in R[str(n)]["bias_over_std"]) for n in LENGTHS))
R["a1_abs_bias_max_from_256"] = float(max(abs(R[str(n)]["bias"][0]) for n in LENGTHS[2:]))
R["a1_abs_bias_over_std_error_max_from_128"] = float(max(abs(R[str(n)]["bias_over_std_error"][0]) for n in LENGTHS[1:]))

# 연습문제: 데이터 길이 4064
T = estimates(4064)
R["exercise_4064"] = {"std": L(T.std(axis=0, ddof=1)), "bias": L(T.mean(axis=0) - TRUE),
                      "std_x_sqrt_n": L(T.std(axis=0, ddof=1) * np.sqrt(4064)),
                      "a1_min": float(T[:, 0].min()), "a1_max": float(T[:, 0].max())}

for k, x in R.items():
    if isinstance(x, dict):
        x = {i: j for i, j in x.items() if i != "a1_values"}
    print(k, x)
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
