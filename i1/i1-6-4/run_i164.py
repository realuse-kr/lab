"""I1-6.4 전체 계산. 잡음 세 종류의 데이터 500벌씩에서 AIC와 교차검증이 고른 차수를 비교한다(약 3분)."""
import json
import numpy as np
from scipy.signal import lfilter
from i1_arx import N, TRUE, a, clean_output, noise, prbs_input
from i1_cv import MAX_ORDER, START, cv_mean_square
from i1_orders import fit_order, mean_square, random_input
from compare_i164 import simulate

REP, FOLDS = 500, (2, 5, 10)
ix, order = np.arange(REP), np.arange(1, MAX_ORDER + 1)
L = lambda x: np.asarray(x, float).tolist()
u, uv = prbs_input(), random_input(2, N)
y0, yv0 = clean_output(u), clean_output(uv)
NOISE = {"arx": lambda s: noise(s, N), "armax": lambda s: noise(s, N, [1, -0.8]), "white": lambda s: noise(s, N, a)}
step = np.r_[0.0, np.ones(100)]                                    # 0~5초, 0.05초(두 번째 샘플)에 0에서 1로
respond = lambda t, n: lfilter(np.r_[0, t[n:]], np.r_[1, t[:n]], step)
ref = respond(TRUE, 2)


def decide(low, high, val, sim, tol):
    """1단계 검증 오차, 2단계 시뮬레이션 오차, 3단계 낮은 차수. 고른 차수의 열 번호와 정해진 단계를 돌려준다"""
    v, s = [(M[ix, low], M[ix, high]) for M in (val, sim)]
    apart = lambda q: np.maximum(*q) / np.minimum(*q) - 1 > tol
    stage = np.where(apart(v), 1, np.where(apart(s), 2, 3))
    use_high = ((stage == 1) & (v[1] < v[0])) | ((stage == 2) & (s[1] < s[0]))
    return np.where(use_high, high, low), stage


R = {"N": N - START, "tolerance": 0.01, "noise": {}}
for g, make in NOISE.items():
    V, val, sim, st, pole = np.zeros((5, REP, MAX_ORDER))
    cv = {K: np.zeros((REP, MAX_ORDER)) for K in FOLDS}
    resp = np.zeros((REP, MAX_ORDER, len(step)))
    for i in ix:
        y, yv = y0 + make(5000 + i), yv0 + make(6000 + i)
        for n in order:
            j, t = n - 1, fit_order(u, y, n, START)
            V[i, j] = mean_square(t, u, y, n, START)
            val[i, j] = np.sqrt(mean_square(t, uv, yv, n, START))
            sim[i, j] = np.sqrt(np.mean((yv - simulate(t, uv, n))[START:] ** 2))
            resp[i, j] = respond(t, n)
            pole[i, j] = np.abs(np.roots(np.r_[1, t[:n]])).max()
            for K in FOLDS:
                cv[K][i, j] = cv_mean_square(u, y, n, K)
    st = np.sqrt(np.mean((resp - ref) ** 2, axis=2))
    aic = (N - START) * np.log(V) + 4 * order
    pa, pick = aic.argmin(1), {K: c.argmin(1) for K, c in cv.items()}
    pc = pick[5]; m = pa != pc
    low, high = np.minimum(pa, pc), np.maximum(pa, pc)
    at = lambda M, q: M[ix, q][m]
    percent = lambda M: 100 * (np.maximum(at(M, low), at(M, high)) / np.minimum(at(M, low), at(M, high)) - 1)
    two = lambda x: dict(median=float(np.median(x)), max=float(x.max()))
    q = R["noise"][g] = dict(
        folds={str(K): dict(same=int(np.sum(x == pa)), cv_lower=int(np.sum(x < pa)), cv_higher=int(np.sum(x > pa)))
               for K, x in pick.items()},
        pick_range=dict(aic=[int(pa.min()) + 1, int(pa.max()) + 1], cv=[int(pc.min()) + 1, int(pc.max()) + 1]),
        differ=int(m.sum()), order_gap=two((high - low)[m]),
        aic_of_cv_pick_minus_min=two(at(aic, pc) - at(aic, pa)),
        aic_gap_over_2=int(np.sum(at(aic, pc) - at(aic, pa) > 2)),
        max_order_picked=int(np.sum((pa == MAX_ORDER - 1) | (pc == MAX_ORDER - 1))),
        cv_rms_of_aic_pick_over_min_percent=two(100 * (np.sqrt(at(cv[5], pa) / at(cv[5], pc)) - 1)),
        val_diff_percent=two(percent(val)), sim_diff_percent=two(percent(sim)), step_diff_percent=two(percent(st)),
        step_between_models=two(np.sqrt(np.mean((resp[ix, low] - resp[ix, high]) ** 2, axis=1))[m]),
        low_smaller={k: int(np.sum(at(M, low) < at(M, high))) for k, M in (("val", val), ("sim", sim), ("step", st))},
        same_order_val_step=int(np.sum((at(val, low) < at(val, high)) == (at(st, low) < at(st, high)))),
        max_pole=float(max(pole[ix, pa].max(), pole[ix, pc].max())), decide={})
    for tol in (0.005, 0.01, 0.02):
        ch, stage = decide(low, high, val, sim, tol)
        good = st[ix, ch] < st[ix, low + high - ch]
        q["decide"][str(tol)] = dict(
            stage=[int(np.sum(m & (stage == k))) for k in (1, 2, 3)],
            low_chosen=[int(np.sum(m & (stage == k) & (ch == low))) for k in (1, 2, 3)],
            step_smaller=[int(np.sum(m & (stage == k) & good)) for k in (1, 2, 3)],
            step_median=float(np.median(st[ix, ch][m])))
    q["step_median"] = dict(aic=float(np.median(at(st, pa))), cv=float(np.median(at(st, pc))),
                            low=float(np.median(at(st, low))), high=float(np.median(at(st, high))))
    q["scatter"] = dict(val_percent=L(100 * (at(val, high) / at(val, low) - 1)), step=L(at(st, high) - at(st, low)))
    if g == "arx":
        R["one"] = dict(aic=L(aic[0]), cv=L(np.sqrt(cv[5][0])), val=L(val[0]), sim=L(sim[0]), step=L(st[0]),
                        pick=dict(aic=int(pa[0]) + 1, cv=int(pc[0]) + 1))

json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("데이터 한 벌 seed 5000", R["one"]["pick"])
for n in range(2, 8):
    print(f"  {n}차 " + "  ".join(f"{k} {R['one'][k][n - 1]:.5f}" for k in ("aic", "cv", "val", "sim", "step")))
for g, q in R["noise"].items():
    print(f"[{g}]")
    for k, x in q.items():
        if k not in ("scatter", "folds", "decide"):
            print(" ", k, x)
        elif k != "scatter":
            for s, w in x.items():
                print(" ", k, s, w)
