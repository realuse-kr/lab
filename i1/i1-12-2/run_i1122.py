"""I1-12.2 전체 계산. 데이터 128샘플 500벌로 FIR 계수 100개의 최소제곱과 리지 정규화(GCV로 λ 선택)를 비교한다."""
import json
import numpy as np
from i1_arx import N, clean_output, noise
from i1_orders import random_input
from i1_reg import LAMBDAS, M, fir_matrix, regularized, ridge_penalty, true_impulse
from ridge_i1122 import gcv_curve

L = lambda x: np.asarray(x, float).tolist()
n, SEEDS = 128, range(5000, 5500)
g = true_impulse()
u = random_input(1, n); y0 = clean_output(u); Phi = fir_matrix(u)
uv = random_input(2, N); yv0 = clean_output(uv); Pv = fir_matrix(uv)       # 검증: 잡음 없는 출력 508샘플
err = lambda th: float(np.sqrt(np.mean((th - g) ** 2)))                    # 임펄스 응답 RMS 오차
val = lambda th: float(np.sqrt(np.mean((yv0 - Pv @ th) ** 2)))             # 검증 RMS
ridge_fixed = lambda yy, lam: np.linalg.solve(Phi.T @ Phi + lam * np.eye(M), Phi.T @ yy)

R = {"n": n, "M": M, "lambdas": L(LAMBDAS), "true_impulse": L(g), "true_rms": err(np.zeros(M)), "true_sum": float(g.sum()),
     "true_max": float(g.max()), "true_argmax_k": int(np.argmax(g)) + 1, "rank": int(np.linalg.matrix_rank(Phi)),
     "PtP_diag": L(np.diag(Phi.T @ Phi)[:3]), "truncation_max": float(np.abs(y0 - Phi @ g).max()), "val_truncation_rms": val(g),
     "val_output_rms": float(np.sqrt(np.mean(yv0 ** 2))),
     "trace_H": [float(np.trace(Phi @ np.linalg.solve(Phi.T @ Phi + lam * np.eye(M), Phi.T))) for lam in LAMBDAS]}

# 잡음이 없을 때의 추정값 = 잡음 평균이 0이므로 고정한 λ에서 추정값의 기댓값
t = np.linalg.lstsq(Phi, y0, rcond=None)[0]
R["noise_free"] = {"ls": {"err": err(t), "sum": float(t.sum()), "max": float(t.max())}}
R["true_max_abs_after_3s"] = float(np.abs(g[60:]).max())                    # 계수 61 ~ 100 (3.05 ~ 5초)
for lam in (1.0, 10.0, 100.0):
    t = ridge_fixed(y0, lam)
    R["noise_free"][f"ridge_{lam:g}"] = {"err": err(t), "sum": float(t.sum()), "max": float(t.max()), "sum_square": float(t @ t),
                                         "farther_from_zero": int(np.sum(np.abs(t) > np.abs(g))), "estimate": L(t)}
R["true_sum_square"] = float(g @ g)
R["column100_prestart_rows"] = int(np.sum(np.arange(n) - M < 0))      # 열 100에서 시작 전 입력 u[0]을 넣은 행

# seed 5000 한 벌
y = y0 + noise(5000, n)
ls5 = np.linalg.lstsq(Phi, y, rcond=None)[0]; r5, lam5, _ = regularized(Phi, y, [("ridge", ridge_penalty())])
G = gcv_curve(Phi, y)
assert LAMBDAS[np.argmin(G)] == lam5
R["seed5000"] = {"lambda": lam5, "ls": L(ls5), "ridge": L(r5), "err": {"ls": err(ls5), "ridge": err(r5)}, "val": {"ls": val(ls5), "ridge": val(r5)},
                 "sum": {"ls": float(ls5.sum()), "ridge": float(r5.sum())}, "max": {"ls": float(ls5.max()), "ridge": float(r5.max())},
                 "gcv": L(G), "min": {"ls": float(ls5.min()), "ridge": float(r5.min())},
                 "diff_rms": {k: float(np.sqrt(np.mean(np.diff(x) ** 2))) for k, x in (("true", g), ("ls", ls5), ("ridge", r5))}, "err_by_lambda": [err(ridge_fixed(y, lam)) for lam in LAMBDAS],
                 "rss_by_lambda": [float(np.sum((y - Phi @ ridge_fixed(y, lam)) ** 2)) for lam in LAMBDAS],
                 "lambda_min_err": float(LAMBDAS[np.argmin([err(ridge_fixed(y, lam)) for lam in LAMBDAS])])}

# 500벌
TH = {"ls": [], "ridge": []}; lam = []
for s in SEEDS:
    y = y0 + noise(s, n)
    TH["ls"].append(np.linalg.lstsq(Phi, y, rcond=None)[0])
    t, l, _ = regularized(Phi, y, [("ridge", ridge_penalty())]); TH["ridge"].append(t); lam.append(l)
lam = np.array(lam); S = {}
for k, T in TH.items():
    T = np.array(T); e = np.array([err(t) for t in T]); v = np.array([val(t) for t in T]); bias = T.mean(0) - g
    S[k] = {"err": e, "val": v, "sum": T.sum(1)}
    R[k] = {"err_mean": float(e.mean()), "err_median": float(np.median(e)), "err_min": float(e.min()), "err_max": float(e.max()),
            "val_mean": float(v.mean()), "val_median": float(np.median(v)), "val_min": float(v.min()), "val_max": float(v.max()),
            "sum_mean": float(T.sum(1).mean()), "sum_std": float(T.sum(1).std(ddof=1)),
            "bias": L(bias), "bias_rms": float(np.sqrt(np.mean(bias ** 2))), "spread": L(T.std(0)),
            "spread_rms": float(np.sqrt(np.mean(T.var(0)))), "mse_all": float(np.mean((T - g) ** 2)),
            "spread_max_k1_99": float(T.std(0)[:-1].max()), "spread_k100": float(T.std(0)[-1]),
            "sum_square_mean": float(np.mean(np.sum(T ** 2, 1)))}
R["ridge_better_impulse"] = int(np.sum(S["ridge"]["err"] < S["ls"]["err"]))
R["ridge_better_val"] = int(np.sum(S["ridge"]["val"] < S["ls"]["val"]))
R["val_ratio_max"] = float((S["ridge"]["val"] / S["ls"]["val"]).max())
R["ridge_spread_smaller_count"] = int(np.sum(np.array(R["ridge"]["spread"]) < np.array(R["ls"]["spread"])))
R["ridge_bias_min_max"] = [float(np.min(R["ridge"]["bias"])), float(np.max(R["ridge"]["bias"]))]
R["err_ratio"] = {"min": float((S["ridge"]["err"] / S["ls"]["err"]).min()), "max": float((S["ridge"]["err"] / S["ls"]["err"]).max()),
                  "median": float(np.median(S["ridge"]["err"] / S["ls"]["err"]))}
R["lambda"] = {"median": float(np.median(lam)), "min": float(lam.min()), "max": float(lam.max()),
               "counts": {f"{x:.4g}": int(np.sum(lam == x)) for x in LAMBDAS if np.any(lam == x)}}
R["per_seed"] = {"lambda": L(lam), "err_ls": L(S["ls"]["err"]), "err_ridge": L(S["ridge"]["err"]),
                 "val_ls": L(S["ls"]["val"]), "val_ridge": L(S["ridge"]["val"])}
for k, x in R.items():
    if k in ("true_impulse", "per_seed", "lambdas"):
        continue
    print(k, {i: j for i, j in x.items() if i not in ("bias", "spread", "estimate", "ls", "ridge", "gcv", "err_by_lambda")}
          if isinstance(x, dict) and k != "noise_free" else x if k != "noise_free" else {i: {a: b for a, b in j.items() if a != "estimate"} for i, j in x.items()})
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
