"""I1-6.3 전체 계산. 훈련 데이터 500벌에서 교차검증이 고른 차수를 센다."""
import json
import numpy as np
from scipy.signal import lfilter
from i1_arx import N, TRUE, a, clean_output, noise, prbs_input
from i1_cv import MAX_ORDER, START, cv_mean_square, fold_index
from i1_orders import fit_order, mean_square, rows
from cross_validation_i163 import cv_rms

REP, GAP = 500, 20
order = np.arange(1, MAX_ORDER + 1)
L = lambda x: np.asarray(x, float).tolist()
u = prbs_input(); y0 = clean_output(u)
NOISE = {"arx": lambda s: noise(s, N), "white": lambda s: noise(s, N, a)}
METHOD = {"arx": {"time5": (5, None), "time2": (2, None), "time10": (10, None), "shuffle5": (5, 0)},
          "white": {"time5": (5, None), "shuffle5": (5, 0)}}
count = lambda pick: np.bincount(pick, minlength=MAX_ORDER + 1)[1:].tolist()
smallest = lambda r: r.argmin(-1) + 1
within1 = lambda r: (r <= 1.01 * r.min(-1, keepdims=True)).argmax(-1) + 1
step = np.r_[0.0, np.ones(100)]                                    # 5초
sim = lambda t, n: lfilter(np.r_[0, t[n:]], np.r_[1, t[:n]], step)
ref = sim(TRUE, 2)
step_rmse = lambda t, n: np.sqrt(np.mean((sim(t, n) - ref) ** 2))


def cv_gap(u, y, n, K=5):
    """뺀 묶음의 양옆 식 20개도 추정에서 뺀다. 남은 식은 뺀 묶음의 식과 같은 측정값을 쓰지 않는다"""
    P, Y = rows(u, y, n, START); k = np.arange(len(Y)); total = 0.0
    for hold in fold_index(len(Y), K):
        keep = (k < hold[0] - GAP) | (k > hold[-1] + GAP)
        t = np.linalg.lstsq(P[keep], Y[keep], rcond=None)[0]
        total += np.sum((Y[hold] - P[hold] @ t) ** 2)
    return total / len(Y)


def fold_mean_square(u, y, n):
    """5묶음 각각의 오차 제곱 평균"""
    P, Y = rows(u, y, n, START); k = np.arange(len(Y))
    fit = [(h, np.setdiff1d(k, h)) for h in fold_index(len(Y), 5)]
    return np.array([np.mean((Y[h] - P[h] @ np.linalg.lstsq(P[j], Y[j], rcond=None)[0]) ** 2) for h, j in fit])


folds = fold_index(N - START, 5)
R = {"equations": N - START, "folds": [dict(first_k=int(h[0] + START), last_k=int(h[-1] + START), size=len(h)) for h in folds]}

# 데이터 한 벌 (seed 5000)
y = y0 + NOISE["arx"](5000)
r = np.array([cv_rms(u, y, n) for n in order])
one = dict(cv_rms=L(r), train_rms=L([np.sqrt(mean_square(fit_order(u, y, n, START), u, y, n, START)) for n in order]),
           smallest=int(smallest(r)), within1=int(within1(r)), over_min_percent=L(100 * (r / r.min() - 1)), fold={})
for n in (2, 5):
    P, Y = rows(u, y, n, START); f, T = [], []
    for h in folds:
        keep = np.setdiff1d(np.arange(len(Y)), h)
        t = np.linalg.lstsq(P[keep], Y[keep], rcond=None)[0]
        T.append(L(t)); f.append(float(np.sqrt(np.mean((Y[h] - P[h] @ t) ** 2))))
    one["fold"][str(n)] = dict(rms=f, theta=T)
one["refit"] = {str(n): dict(theta=L(fit_order(u, y, n, START)), step_rmse=float(step_rmse(fit_order(u, y, n, START), n)))
                for n in (2, 5)}
R["one"] = one

R["noise"] = {}
for g, make in NOISE.items():
    CV = {m: np.zeros((REP, MAX_ORDER)) for m in [*METHOD[g], "gap5"]}
    ST, TR = np.zeros((REP, MAX_ORDER)), np.zeros((REP, MAX_ORDER))
    for i in range(REP):
        y = y0 + make(5000 + i)
        for n in order:
            t = fit_order(u, y, n, START)
            ST[i, n - 1], TR[i, n - 1] = step_rmse(t, n), mean_square(t, u, y, n, START)
            for m, (K, s) in METHOD[g].items():
                CV[m][i, n - 1] = cv_mean_square(u, y, n, K, s)
            CV["gap5"][i, n - 1] = cv_gap(u, y, n)
    ix = np.arange(REP); R["noise"][g] = {"train_min_count": count(smallest(TR))}
    for m, c in CV.items():
        r = np.sqrt(c); p, q = smallest(r), within1(r)
        R["noise"][g][m] = dict(rms=L(np.sqrt(c.mean(0))), count_smallest=count(p), count_within1=count(q))
        if m == "time5":
            sp, sq, d = ST[ix, p - 1], ST[ix, q - 1], p != q
            R["noise"][g][m]["order2_over_min_percent"] = dict(median=float(np.median(100 * (r[:, 1] / r.min(1) - 1))),
                                                               max=float(np.max(100 * (r[:, 1] / r.min(1) - 1))))
            R["noise"][g][m]["step_rmse"] = dict(
                median_smallest=float(np.median(sp)), median_within1=float(np.median(sq)), differ=int(d.sum()),
                differ_median_smallest=float(np.median(sp[d])), differ_median_within1=float(np.median(sq[d])),
                differ_within1_smaller=int(np.sum(sq[d] < sp[d])), differ_within1_larger=int(np.sum(sq[d] > sp[d])))
            # 두 차수가 다른 데이터에서, 5묶음 가운데 1% 기준으로 고른 작은 차수의 오차가 더 작은 묶음의 수
            wins = []
            for i in np.flatnonzero(d):
                y = y0 + make(5000 + i)
                wins.append(int(np.sum(fold_mean_square(u, y, q[i]) < fold_mean_square(u, y, p[i]))))
            R["noise"][g][m]["folds_won_by_within1"] = np.bincount(wins, minlength=6).tolist()

json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("식", R["equations"], R["folds"])
for k, x in R["one"].items():
    print("one", k, x)
for g, q in R["noise"].items():
    print(f"[{g}]")
    for m, w in q.items():
        print(" ", m, w)
