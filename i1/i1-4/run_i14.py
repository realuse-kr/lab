"""I1-4 전체 계산: 한 번 추정, 예측 한 스텝씩, c1을 고정한 최소제곱, 500번 반복, 새 데이터의 예측 오차."""
import json
import numpy as np
from armax_i14 import fit_armax, minimize_squares, prediction_error
from i1_arx import N, TRUE, a, b, clean_output, e_std, least_squares, noise, p, prbs_input, regressors
from scipy.signal import lfilter

REP, S0 = p["repeats"], p["noise_first_seed"]
u = prbs_input()
y0 = clean_output(u)
rms = lambda r: float(np.sqrt(np.mean(r**2)))
lag1 = lambda r: float(r[1:] @ r[:-1] / (r @ r))
L = lambda x: np.asarray(x).tolist()
R = {"true": L(TRUE), "clean_std": float(y0.std()), "cases": {}}


def step_shape(x):
    """계단 응답의 정상 상태 값, 최댓값, 오버슈트(%), 극점의 크기"""
    s = lfilter([0, x[2], x[3]], [1, x[0], x[1]], np.ones(400))
    return dict(gain=float((x[2] + x[3]) / (1 + x[0] + x[1])), peak=float(s.max()), overshoot=float((s.max() / s[-1] - 1) * 100),
                pole_abs=L(np.abs(np.roots([1, x[0], x[1]]))), poles=[[z.real, z.imag] for z in np.roots([1, x[0], x[1]])])


R["true_step"] = step_shape(TRUE)
for c1 in (-0.8, 0.0):
    C = (1.0, c1)
    full = np.append(TRUE, c1)
    d = {"e_std": e_std(C), "minus_c1_var_e": -c1 * e_std(C) ** 2}
    data = [y0 + noise(S0 + i, N, C) for i in range(REP)]
    A = np.array([np.append(least_squares(u, y), 0.0) for y in data])
    fits = [fit_armax(u, y) for y in data]
    X = np.array([f.x for f in fits])
    PY = [regressors(u, y) for y in data]
    # 한 번 추정 (seed 5000)
    P, Y = PY[0]
    ra, rx = prediction_error(A[0], P, Y), prediction_error(X[0], P, Y)
    e = np.random.default_rng(S0).normal(0, e_std(C), N + 500)[502:]
    d["one"] = dict(arx=L(A[0]), armax=L(X[0]), nfev=int(fits[0].nfev), rms_arx=rms(ra), rms_armax=rms(rx), rms_e=rms(e),
                    lag1_arx=lag1(ra), lag1_armax=lag1(rx), lag1_e=lag1(e), step_arx=step_shape(A[0]), step_armax=step_shape(X[0]))
    # k = 2~5의 예측을 한 스텝씩 계산
    rows, prev = [], 0.0
    for i in range(4):
        base = float(P[i] @ X[0, :4])
        pred = base + X[0, 4] * prev
        rows.append(dict(k=i + 2, base=base, prev_err=prev, c1_term=float(X[0, 4] * prev), pred=float(pred), y=float(Y[i]), err=float(Y[i] - pred)))
        prev = float(Y[i] - pred)
    d["steps"] = rows
    assert np.allclose([r["err"] for r in rows], rx[:4])
    # c1을 고정하면 최소제곱 한 번으로 풀린다: P와 Y를 1/C(q)로 거른 뒤 푼다
    grid = np.round(np.arange(-0.95, 0.951, 0.05), 2)
    fixed = []
    for g in grid:
        Pf, Yf = lfilter([1.0], [1.0, g], P, axis=0), lfilter([1.0], [1.0, g], Y)
        t = np.linalg.lstsq(Pf, Yf, rcond=None)[0]
        fixed.append((rms(Yf - Pf @ t), t[0]))
    d["fixed_c1"] = dict(c1=L(grid), rms=[f[0] for f in fixed], a1=[float(f[1]) for f in fixed])
    # 500번 반복
    n = np.sqrt(REP)
    for name, T, k in (("arx", A, 4), ("armax", X, 5)):
        bias, sd = T.mean(0)[:k] - full[:k], T.std(0, ddof=1)[:k]
        err = [prediction_error(t, *q) for t, q in zip(T, PY)]
        new = [prediction_error(t, *regressors(u, y0 + noise(S0 + 1000 + i, N, C))) for i, t in enumerate(T)]
        d[name] = dict(bias=L(bias), std=L(sd), two_se=L(2 * sd / n), a1=L(T[:, 0]), rms_mean=float(np.mean([rms(r) for r in err])),
                       rms_new=[rms(r) for r in new], lag1=[lag1(r) for r in err], step_mean=step_shape(T.mean(0)))
        d[name]["rms_new_mean"] = float(np.mean(d[name]["rms_new"]))
        d[name]["lag1_5_50_95"] = L(np.percentile(d[name]["lag1"], [5, 50, 95]))
        d[name]["lag1_min_max"] = [min(d[name]["lag1"]), max(d[name]["lag1"])]
    d["armax"].update(all_success=all(f.success for f in fits), max_abs_c1=float(np.abs(X[:, 4]).max()),
                      nfev_min_median_max=[int(np.min([f.nfev for f in fits])), float(np.median([f.nfev for f in fits])), int(np.max([f.nfev for f in fits]))])
    d["new_armax_smaller"] = int(sum(np.array(d["armax"]["rms_new"]) < np.array(d["arx"]["rms_new"])))
    # 시작값의 c1을 -0.5, 0.5로 바꿔도 같은 값에 닿는지
    gap = 0.0
    lim = np.array([np.inf] * 4 + [0.999])
    for i in range(REP):
        for s in (-0.5, 0.5):
            q = minimize_squares(prediction_error, np.append(A[i, :4], s), args=PY[i], bounds=(-lim, lim), x_scale=[1, 1, .1, .1, 1])
            gap = max(gap, float(np.abs(q.x - X[i]).max()))
    d["start_gap_max"] = gap
    R["cases"][str(c1)] = d
    print(f"데이터의 c1 = {c1}, e의 표준편차 {e_std(C):.4f}")
    print("  한 번(seed 5000) ARX  ", np.round(A[0, :4], 4), f"RMS {rms(ra):.4f} 이웃 상관 {lag1(ra):.3f}")
    print("  한 번(seed 5000) ARMAX", np.round(X[0], 4), f"RMS {rms(rx):.4f} 이웃 상관 {lag1(rx):.3f}, 함수 평가 {fits[0].nfev}번")
    print(f"  같은 구간의 e: RMS {rms(e):.4f} 이웃 상관 {lag1(e):.3f}")
    for name in ("arx", "armax"):
        q = d[name]
        print(f"  500번 {name:5s} 편향 {np.round(q['bias'], 4)} 표준편차 {np.round(q['std'], 4)} 2×표준편차/√500 {np.round(q['two_se'], 4)}")
        print(f"        예측 오차 RMS 평균 {q['rms_mean']:.4f}, 새 데이터 {q['rms_new_mean']:.4f}, 이웃 상관 5·50·95% {np.round(q['lag1_5_50_95'], 3)}")
    print(f"  새 데이터에서 ARMAX의 RMS가 더 작은 경우 {d['new_armax_smaller']}/500, 시작값을 바꿨을 때 최대 차이 {gap:.1e}")
# 차수가 모자란 경우: c1 = 0인 데이터 한 벌에 1차 ARX 모델을 맞춘다
y = y0 + noise(S0, N, (1.0, 0.0))
P1 = np.column_stack([-y[1:-1], u[1:-1]])
R["order1_arx_lag1"] = lag1(y[2:] - P1 @ np.linalg.lstsq(P1, y[2:], rcond=None)[0])
print(f"c1 = 0 데이터에 1차 ARX 모델: 이웃한 예측 오차의 상관 {R['order1_arx_lag1']:.3f}")
# 잡음의 구조가 다른 데이터: C = A(출력에 바로 더해지는 백색 측정 잡음)를 1차 C로 추정
X = np.array([fit_armax(u, y0 + noise(S0 + i, N, a)).x for i in range(REP)])
R["white_meas"] = dict(armax_bias=L(X.mean(0)[:4] - TRUE), armax_std=L(X.std(0, ddof=1)), two_se=L(2 * X.std(0, ddof=1) / np.sqrt(REP)), c1_mean=float(X[:, 4].mean()),
                       arx_a1_bias=float(np.mean([least_squares(u, y0 + noise(S0 + i, N, a))[0] for i in range(REP)]) - TRUE[0]))
print("백색 측정 잡음 데이터를 1차 C로 추정: a1의 편향", round(R["white_meas"]["armax_bias"][0], 4), "ARX의 a1 편향", round(R["white_meas"]["arx_a1_bias"], 4), "c1의 평균", round(R["white_meas"]["c1_mean"], 3))
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1)
