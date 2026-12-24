"""I1-8.2 전체 계산. 데이터 한 벌의 공분산, a1을 옮겼을 때의 잔차 RMS, 바꿔 계산한 세 값의 표준오차."""
import json
import numpy as np
from i1_arx import N, TRUE, Ts, clean_output, e_std, noise, prbs_input, regressors
from errorbar_i182 import NAMES, fit_with_covariance

L = lambda x: np.asarray(x, float).tolist()
u = prbs_input()
y = clean_output(u) + noise(5000, N)
P, Y = regressors(u, y)
theta, s, C = fit_with_covariance(u, y)
se = np.sqrt(np.diag(C))
corr = C / np.outer(se, se)
rms = lambda t: float(np.sqrt(np.mean((Y - P @ t) ** 2)))
eps = Y - P @ theta
r = np.array([eps[m:] @ eps[:-m] for m in range(1, 26)]) / (eps @ eps)

R = {"equations": len(Y), "names": NAMES, "theta": L(theta), "true": L(TRUE), "sum_square": float(eps @ eps), "s": float(s),
     "e_std": float(e_std((1.0,))), "rms_true_coefficients": rms(TRUE), "PtP": L(P.T @ P), "C": L(C), "se": L(se), "half95": L(1.96 * se),
     "corr": L(corr), "distance_over_se": L((theta - TRUE) / se), "half95_over_theta_percent": L(196 * se / np.abs(theta)),
     "acorr_outside": int(np.sum(np.abs(r) > 1.96 / np.sqrt(len(Y)))), "acorr_max": float(np.max(np.abs(r)))}


def refit(a1):
    """a1을 고정하고 나머지 세 계수를 최소제곱으로 다시 구한다"""
    return np.r_[a1, np.linalg.lstsq(P[:, 1:], Y - P[:, 0] * a1, rcond=None)[0]]


# a1을 막대 끝으로 옮긴다. 하나는 나머지 계수를 그대로 두고, 하나는 공분산의 비율로 함께 옮긴다
d = 1.96 * se[0]
only = theta + np.array([d, 0, 0, 0])
along = theta + C[:, 0] / C[0, 0] * d
grid = np.linspace(-1, 1, 41) * d
R["move"] = {"d": float(d), "rms": rms(theta), "only": L(only), "rms_only": rms(only), "along": L(along), "rms_along": rms(along),
             "refit_max_difference": float(np.max(np.abs(refit(theta[0] + d) - along))),
             "grid": L(grid), "rms_only_grid": [rms(theta + np.array([g, 0, 0, 0])) for g in grid],
             "rms_refit_grid": [rms(refit(theta[0] + g)) for g in grid]}


def physical(t):
    """극점 z를 s = ln(z)/Ts로 바꿔 고유 진동수와 감쇠비를 구하고, 이득은 (b1 + b2)/(1 + a1 + a2)"""
    p = np.log(np.roots([1, t[0], t[1]])[0]) / Ts
    return np.array([abs(p), -p.real / abs(p), (t[2] + t[3]) / (1 + t[0] + t[1])])


def jacobian(t, h=1e-6):
    """계수를 하나씩 h만큼 바꿔 세 값이 변한 비율을 구한다"""
    return np.column_stack([(physical(t + h * i) - physical(t - h * i)) / (2 * h) for i in np.eye(4)])


J, J5 = jacobian(theta), jacobian(theta, 1e-5)                      # J5는 h를 10배로 바꾼 확인용
full = np.sqrt(np.diag(J @ C @ J.T))
diagonal = np.sqrt(np.diag(J @ np.diag(np.diag(C)) @ J.T))
R["physical"] = {"names": ["wn", "zeta", "gain"], "value": L(physical(theta)), "true": L(physical(TRUE)), "J": L(J), "se": L(full),
                 "se_diagonal_only": L(diagonal), "ratio": L(diagonal / full), "half95": L(1.96 * full),
                 "distance_over_se": L((physical(theta) - physical(TRUE)) / full),
                 "se_with_step_1e-5": L(np.sqrt(np.diag(J5 @ C @ J5.T)))}
v = C[0, 0] + C[1, 1]
R["a1_plus_a2"] = {"value": float(theta[0] + theta[1]), "se": float(np.sqrt(v + 2 * C[0, 1])), "se_diagonal_only": float(np.sqrt(v))}
R["a1_minus_a2"] = {"se": float(np.sqrt(v - 2 * C[0, 1])), "se_diagonal_only": float(np.sqrt(v))}

# 연습문제: PRBS를 4번 반복한 데이터 한 벌
u4 = prbs_input(4)
t4, s4, C4 = fit_with_covariance(u4, clean_output(u4) + noise(5000, 4 * N))
R["exercise"] = {"samples": len(u4), "s": float(s4), "theta": L(t4), "se": L(np.sqrt(np.diag(C4))),
                 "ratio": L(np.sqrt(np.diag(C4)) / se), "corr_a1_a2": float(C4[0, 1] / np.sqrt(C4[0, 0] * C4[1, 1]))}
for k, x in R.items():
    print(k, {i: j for i, j in x.items() if "grid" not in i} if isinstance(x, dict) else x)
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
