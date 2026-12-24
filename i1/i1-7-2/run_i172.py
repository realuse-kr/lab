"""I1-7.2 전체 계산. 잡음과 모델의 조합 7개에서 잔차의 자기상관을 500벌씩 계산하고 판정한다."""
import json
import numpy as np
from scipy.stats import binom
from i1_arx import N, TRUE, a, clean_output, e_std, noise, prbs_input
from i1_models import color_noise, estimate, prediction_error, simulate
from acorr_i172 import autocorrelation, judge, residual

REP, LAGS = 500, 25
L = lambda x: np.asarray(x, float).tolist()
u = prbs_input(); y0 = clean_output(u)
NOISE = {"arx": lambda s: noise(s, N), "armax": lambda s: noise(s, N, [1, -0.8]),
         "white": lambda s: noise(s, N, a), "ar1": lambda s: color_noise(s, N)}
CASES = [("arx", "ARX1"), ("arx", "ARX"), ("arx", "OE"), ("armax", "ARX"), ("armax", "ARMAX"),
         ("white", "ARX"), ("white", "OE")]
step = np.r_[0.0, np.ones(100)]                                    # 5초
ref = simulate(TRUE, step)
count = N - 2                                                      # k = 2~507의 잔차 506개
limit = 1.96 / np.sqrt(count)

R = {"residuals": count, "limit95": limit, "limit95_double": 2 * limit, "limit99": 2.5758293 / np.sqrt(count),
     "limit95_100_residuals": 1.96 / 10, "expected_outside": LAGS * 0.05,
     "binomial_4_or_more": float(binom.sf(3, LAGS, 0.05)), "binomial_1_or_more": float(binom.sf(0, LAGS, 0.05)),
     "e_std": {"arx": float(e_std([1.0])), "armax": float(e_std([1, -0.8])), "white": float(e_std(a))}, "cases": {}}
for g, kind in CASES:
    A, S, D = [], [], []
    for i in range(REP):
        y = y0 + NOISE[g](5000 + i)
        e = residual(kind, u, y)
        r = autocorrelation(e)
        A.append(r)
        z = e - e.mean()
        D.append(np.max(np.abs(autocorrelation(z) - r)))           # 평균을 빼고 계산한 값과의 차이
        if i == 0:
            one = dict(r=L(r), outside=judge(r, count)[1], left=judge(r, count)[2], rms=float(np.sqrt(np.mean(e**2))),
                       sum_square=float(e @ e), sum_lag1=float(e[1:] @ e[:-1]))
        if kind != "ARX1":
            S.append(np.sqrt(np.mean((simulate(estimate(kind, u, y)[0], step) - ref) ** 2)))
    A = np.array(A)
    J = [judge(r, count) for r in A]
    out = np.array([j[1] for j in J])
    R["cases"][f"{g}_{kind}"] = c = dict(
        one=one, mean_r=L(A.mean(0)), outside_mean=float(out.mean()), outside_total=int(out.sum()),
        outside_ge1=int(np.sum(out >= 1)), outside_ge4=int(np.sum(out >= 4)), outside_min=int(out.min()), outside_max=int(out.max()),
        any_over_double=int(np.sum(np.abs(A).max(1) > 2 * limit)), left=int(sum(j[2] for j in J)),
        lag1_outside=int(np.sum(np.abs(A[:, 0]) > limit)), lag1_min=float(A[:, 0].min()), lag1_max=float(A[:, 0].max()),
        max_abs_r=float(np.abs(A).max()), mean_removed_max_change=float(max(D)),
        step_rmse_median=float(np.median(S)) if S else None, step_rmse_one=float(S[0]) if S else None)
    print(f"{g:5s} {kind:5s} r[1]~r[3] 평균 {np.round(A.mean(0)[:3], 3)}  벗어난 지연 평균 {out.mean():.3f}개"
          f"  4개 이상 {c['outside_ge4']}벌  2배 초과 {c['any_over_double']}벌  판정 {c['left']}벌")
    print("   ", {k: v for k, v in c.items() if k not in ("one", "mean_r")})
    print("     seed 5000:", {k: v for k, v in one.items() if k != "r"}, "r", np.round(one["r"], 4).tolist())

# 참 계수를 넣은 2차 ARX 모델의 잔차(armax): e[k] - 0.8e[k-1]
T = np.array([autocorrelation(prediction_error("ARX", TRUE, u, y0 + NOISE["armax"](5000 + i)))[:2] for i in range(REP)])
R["armax_true_coefficients"] = {"mean_r1_r2": L(T.mean(0)), "theory_r1": -0.8 / (1 + 0.8**2)}
# 출력 잡음 v 자체의 지연 1 자기상관(arx). OE 모델의 잔차와 비교한다
R["arx_noise_mean_r1"] = float(np.mean([autocorrelation(NOISE["arx"](5000 + i)[2:])[0] for i in range(REP)]))
# 연습문제: v[k] = 0.9v[k-1] + e[k]인 잡음과 2차 ARX 모델
r = autocorrelation(residual("ARX", u, y0 + NOISE["ar1"](5000)))
R["exercise"] = {"r": L(r), "outside": judge(r, count)[1], "left": judge(r, count)[2]}
for k in R:
    if k != "cases":
        print(k, R[k])
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
