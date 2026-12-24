"""I1-6.2 전체 계산. 훈련 데이터 500벌, 잡음 세 종류에서 AIC, AICc, BIC가 고른 차수를 센다."""
import json
import numpy as np
from scipy.signal import lfilter
from scipy.stats import chi2
from i1_arx import N as total, TRUE, a, clean_output, noise, prbs_input
from i1_orders import fit_order, mean_square, random_input
from aic_i162 import MAX_ORDER, N, START, training_error

REP = 500
order = np.arange(1, MAX_ORDER + 1)
d = 2 * order
L = lambda x: np.asarray(x, float).tolist()
u = prbs_input(); y0 = clean_output(u)
uv = random_input(2, total); yv0 = clean_output(uv)
NOISE = {"arx": lambda s: noise(s, total), "armax": lambda s: noise(s, total, [1, -0.8]),
         "white": lambda s: noise(s, total, a)}
count = lambda pick: np.bincount(pick, minlength=MAX_ORDER + 1)[1:].tolist()
step = np.r_[0.0, np.ones(100)]                                    # 5초
sim = lambda t, n: lfilter(np.r_[0, t[n:]], np.r_[1, t[:n]], step)
ref = sim(TRUE, 2)


def criteria(V, n_used=N):
    fit = n_used * np.log(V)
    aic = fit + 2 * d
    return {"aic": aic, "aicc": aic + 2 * d * (d + 1) / (n_used - d - 1), "bic": fit + d * np.log(n_used)}


R = {"N": N, "penalty_two_coef": {"aic": 4.0, "bic": float(2 * np.log(N))},
     "need_rms_drop_percent": {"aic": float(100 * (1 - np.exp(-2 / N))), "bic": float(100 * (1 - np.exp(-np.log(N) / N)))},
     "aicc_extra": {str(n): 4 * n * (2 * n + 1) / (N - 2 * n - 1) for n in (2, 3, 20)},
     "chi2_over": {"aic": float(chi2.sf(4, 2)), "bic": float(chi2.sf(2 * np.log(N), 2))}}

# 데이터 한 벌 (seed 5000)
y = y0 + NOISE["arx"](5000)
V = training_error(u, y); c = criteria(V)
R["one"] = dict(rms=L(np.sqrt(V)), fit=L(N * np.log(V)), **{k: L(x) for k, x in c.items()},
                pick={k: int(order[x.argmin()]) for k, x in c.items()},
                step_rmse={str(n): float(np.sqrt(np.mean((sim(fit_order(u, y, n, START), n) - ref) ** 2)))
                           for n in (2, 3)})
const = N * (np.log(2 * np.pi) + 1)
R["one_forms"] = {"V": L(V[1:3]), "ln_V": L(np.log(V[1:3])), "aic": L(c["aic"][1:3]), "nAIC": L(c["aic"][1:3] / N),
                  "add_constant": L(c["aic"][1:3] + const), "constant": float(const),
                  "rms_drop_percent_2to3": float(100 * (1 - np.sqrt(V[2] / V[1])))}
V1000 = np.array([mean_square(fit_order(u, 1000 * y, n, START), u, 1000 * y, n, START) for n in order])
R["unit_times_1000"] = dict(aic=L(criteria(V1000)["aic"]), pick=int(order[criteria(V1000)["aic"].argmin()]),
                            shift=float(N * np.log(1e6)))

R["noise"] = {}
for g, make in NOISE.items():
    TR = np.zeros((REP, MAX_ORDER)); VA, ST = TR.copy(), TR.copy()
    for i in range(REP):
        y = y0 + make(5000 + i); yv = yv0 + make(6000 + i)
        for n in order:
            t = fit_order(u, y, n, START)
            TR[i, n - 1] = mean_square(t, u, y, n, START)
            VA[i, n - 1] = mean_square(t, uv, yv, n, START)         # 벌점의 크기를 확인할 때만 쓴다
            ST[i, n - 1] = np.sqrt(np.mean((sim(t, n) - ref) ** 2))
    pick = {k: x.argmin(1) for k, x in criteria(TR).items()}
    ln = np.log(TR); aic_pick = pick["aic"]
    same = {"nAIC": ln + 2 * d / N, "add_constant": N * ln + 2 * d + N * (np.log(2 * np.pi) + 1)}
    drop = N * (ln[:, 1] - ln[:, 2])
    gap = N * (np.log(VA) - ln)
    R["noise"][g] = dict(
        count={k: count(x + 1) for k, x in pick.items()}, train_min_count=count(TR.argmin(1) + 1),
        median_pick={k: float(np.median(x + 1)) for k, x in pick.items()},
        step_rmse_median={k: float(np.median(ST[np.arange(REP), x])) for k, x in pick.items()},
        step_rmse_median_order2=float(np.median(ST[:, 1])),
        aic_vs_bic_step=dict(aic_smaller=int(np.sum(ST[np.arange(REP), pick["aic"]] < ST[np.arange(REP), pick["bic"]])),
                             bic_smaller=int(np.sum(ST[np.arange(REP), pick["aic"]] > ST[np.arange(REP), pick["bic"]]))),
        aic_bic_differ=int(np.sum(pick["aic"] != pick["bic"])),
        same_pick={k: int(np.sum(x.argmin(1) == aic_pick)) for k, x in same.items()},
        drop2to3=dict(mean=float(drop.mean()), over4=int(np.sum(drop > 4)), over_bic=int(np.sum(drop > 2 * np.log(N))),
                      min=float(drop.min()), max=float(drop.max())),
        validation_rise2to3=float(np.mean(N * np.log(VA[:, 2] / VA[:, 1]))),
        gap_per_two_coef=float((gap[:, 19].mean() - gap[:, 1].mean()) / 18))
    if g == "arx":
        R["drop2to3_values"] = L(drop)
        over = aic_pick > 1                                        # 3차 이상을 고른 데이터
        s_pick = ST[np.arange(REP), aic_pick]
        R["aic_over_order2"] = dict(count=int(over.sum()), drop2to3_over4=int(np.sum(over & (drop > 4))),
                                    step_larger_than_order2=int(np.sum(s_pick[over] > ST[over, 1])),
                                    step_median=float(np.median(s_pick[over])),
                                    step_median_order2=float(np.median(ST[over, 1])))

# 차수마다 쓰는 샘플 수가 다른 경우: n차를 k = n부터 계산하면 N = 508 - n
pick_sum, pick_mean, pick_1000, one = [], [], [], None
for i in range(REP):
    y = y0 + NOISE["arx"](5000 + i)
    V = np.array([mean_square(fit_order(u, y, n, n), u, y, n, n) for n in order]); Nn = total - order
    x = Nn * np.log(V) + 2 * d
    pick_sum.append(x.argmin() + 1); pick_mean.append((np.log(V) + 2 * d / Nn).argmin() + 1)
    pick_1000.append((x + Nn * np.log(1e6)).argmin() + 1)           # 출력의 단위를 1/1000로 바꾼 경우
    if i == 0:
        one = dict(aic=L(x), N=Nn.tolist(), V=L(V))
R["unequal_N"] = dict(one=one, count_sum=count(np.array(pick_sum)), count_mean=count(np.array(pick_mean)),
                      count_sum_unit_times_1000=count(np.array(pick_1000)))

json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, x in R.items():
    if k == "noise":
        for g, q in x.items():
            print(f"[{g}]"); [print(" ", m, w) for m, w in q.items()]
    elif k != "drop2to3_values":
        print(k, x)
