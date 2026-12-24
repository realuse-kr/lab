"""I1-12.3 전체 계산. 데이터 64, 128, 256샘플 × 잡음 500벌에서 FIR 셋(최소제곱, 리지, TC)과 ARX 둘(2차, AIC)의
검증 RMS와 임펄스 응답 오차를 비교한다. 잡음은 ARX 가정(주 조건)과 백색 측정 잡음(추가 조건) 두 가지."""
import json
import numpy as np
from scipy.signal import lfilter
from i1_arx import N, TRUE, Ts, a, clean_output, noise
from i1_orders import random_input
from i1_reg import ALPHAS, LAMBDAS, M, fir_matrix, tc_penalty, true_impulse
from compare_i1123 import fit_all, predict

L = lambda x: np.asarray(x, float).tolist()
NAMES = ("FIR 최소제곱", "FIR 리지", "FIR TC", "ARX 2차", "ARX AIC")
KEYS = ("ls", "ridge", "tc", "arx2", "arx_aic")
LENGTHS = (64, 128, 256)
SEEDS = range(5000, 5500)
NOISES = {"arx": (1.0,), "white": tuple(a)}       # A(q)v = e(ARX 가정), v = e(백색 측정 잡음)
g = true_impulse()
uv = random_input(2, N)                           # 검증 입력 508샘플
yv0 = clean_output(uv)                            # 검증 입력의 잡음 없는 출력
rms = lambda x: float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def impulse(o, t):
    """모델의 임펄스 응답 1 ~ M샘플. FIR은 계수 그대로, ARX는 k = 0에서만 1인 입력의 출력"""
    if o == 0:
        return t
    return lfilter(np.r_[0, t[o:]], np.r_[1, t[:o]], np.r_[1.0, np.zeros(M)])[1:]


def stats(x):
    x = np.asarray(x)
    f = x[np.isfinite(x)]
    return {"median": float(np.median(x)), "mean_finite": float(f.mean()), "q25": float(np.quantile(x, 0.25)),
            "q75": float(np.quantile(x, 0.75)), "min": float(x.min()), "max": float(x.max()), "inf_count": int(len(x) - len(f))}


R = {"names": dict(zip(KEYS, NAMES)), "lengths": LENGTHS, "lambdas": L(LAMBDAS), "validation_output_rms": rms(yv0),
     "impulse_true_rms": rms(g), "impulse_true_sum": float(g.sum()), "arx2_true_theta": L(TRUE)}
# TC 벌점 θᵀKθ를 이웃 계수 차이의 가중 제곱합 Σ(θk − θk+1)²/(α^k − α^(k+1)) + θM²/α^M으로 쓴 행렬과 비교한다
R["tc_penalty_check"] = {}
for al in ALPHAS:
    d = al ** np.arange(1, M + 1); K2 = np.zeros((M, M))
    for i in range(M - 1):
        w = 1 / (d[i] - d[i + 1]); K2[i:i + 2, i:i + 2] += w * np.array([[1, -1], [-1, 1]])
    K2[-1, -1] += 1 / d[-1]
    R["tc_penalty_check"][str(al)] = {"relative_max_diff": float(np.abs(tc_penalty(al) - K2).max() / np.abs(K2).max()),
                                      "weight_first_difference": float(1 / (d[0] - d[1])), "weight_last_difference": float(1 / (d[-2] - d[-1])),
                                      "weight_last_coefficient": float(1 / d[-1])}
print("TC 벌점 확인", {k: f"{v['relative_max_diff']:.1e}" for k, v in R["tc_penalty_check"].items()})
for nk, C in NOISES.items():
    R[nk] = {}
    for n in LENGTHS:
        u = random_input(1, n)
        y0 = clean_output(u)
        V = {k: [] for k in KEYS}; Vm = {k: [] for k in KEYS}; E = {k: [] for k in KEYS}; P = []; T2 = []
        for s in SEEDS:
            y = y0 + noise(s, n, C)
            yv = yv0 + noise(s + 1000, N, C)      # 측정한 검증 출력(검증 잡음 seed = 훈련 seed + 1000)
            models, picks = fit_all(u, y)
            P.append(picks)
            T2.append(models["ARX 2차"][1])
            for k, (o, t) in zip(KEYS, models.values()):
                yh = predict(o, t, uv)
                ok = np.all(np.isfinite(yh)) and np.abs(yh).max() < 1e3
                V[k].append(rms(yv0 - yh) if ok else float("inf"))
                Vm[k].append(rms(yv - yh) if ok else float("inf"))
                E[k].append(rms(impulse(o, t) - g) if ok else float("inf"))
            if nk == "arx" and n == 64 and s == 5000:
                R["seed5000_n64"] = {"t_s": L(np.arange(N) * Ts), "u_val": L(uv), "y_val_noisefree": L(yv0), "picks": picks,
                                     "y_hat": {k: L(predict(o, t, uv)) for k, (o, t) in zip(KEYS, models.values())},
                                     "val_rms": {k: V[k][-1] for k in KEYS}, "impulse_err": {k: E[k][-1] for k in KEYS},
                                     "fir_sum": {k: float(t.sum()) for k, (o, t) in zip(KEYS, models.values()) if o == 0},
                                     "arx2_theta": L(models["ARX 2차"][1])}
        Vn = {k: np.array(v) for k, v in V.items()}
        best = np.argmin(np.column_stack([Vn[k] for k in KEYS]), axis=1)
        lam_r = np.array([p["ridge_lambda"] for p in P]); lam_t = np.array([p["tc_lambda"] for p in P])
        orders = np.array([p["aic_order"] for p in P])
        Phi = fir_matrix(u)
        r = {"equations_fir": n, "equations_arx": n - 10, "fir_rank": int(np.linalg.matrix_rank(Phi)),
             "val_rms_noisefree": {k: stats(v) for k, v in V.items()}, "val_rms_measured": {k: stats(v) for k, v in Vm.items()},
             "impulse_err_mean": {k: float(np.mean(v)) for k, v in E.items()}, "impulse_err_median": {k: float(np.median(v)) for k, v in E.items()},
             "best_count": {k: int(np.sum(best == i)) for i, k in enumerate(KEYS)},
             "better_than_arx2": {k: int(np.sum(Vn[k] < Vn["arx2"])) for k in KEYS if k != "arx2"},
             "better_than_arx_aic": {k: int(np.sum(Vn[k] < Vn["arx_aic"])) for k in KEYS if k != "arx_aic"},
             "tc_over_arx2": stats(Vn["tc"] / Vn["arx2"]), "ridge_over_ls_val": stats(Vn["ridge"] / Vn["ls"]),
             "tc_better_than_ridge": int(np.sum(Vn["tc"] < Vn["ridge"])),
             "ridge_lambda": {"median": float(np.median(lam_r)), "min": float(lam_r.min()), "max": float(lam_r.max()),
                              "at_smallest": int(np.sum(lam_r == LAMBDAS[0])), "at_largest": int(np.sum(lam_r == LAMBDAS[-1]))},
             "tc_lambda": {"median": float(np.median(lam_t)), "min": float(lam_t.min()), "max": float(lam_t.max()),
                           "at_smallest": int(np.sum(lam_t == LAMBDAS[0])), "at_largest": int(np.sum(lam_t == LAMBDAS[-1]))},
             "tc_alpha_counts": {str(al): int(sum(p["tc_alpha"] == al for p in P)) for al in (0.8, 0.85, 0.9, 0.95)},
             "aic_order_counts": L(np.bincount(orders, minlength=11)[1:]),
             "arx2_theta_mean": L(np.mean(T2, 0)), "arx2_theta_std": L(np.std(T2, 0, ddof=1))}
        for k, lam in (("ridge", lam_r), ("tc", lam_t)):   # GCV가 가장 작은 후보 λ = 0.001을 고른 벌의 검증 RMS
            m = lam == LAMBDAS[0]
            r[k + "_lambda"]["val_median_at_smallest"] = float(np.median(Vn[k][m])) if m.any() else None
            r[k + "_lambda"]["val_median_others"] = float(np.median(Vn[k][~m]))
        w = Vn["tc"] < Vn["arx2"]                  # TC가 ARX 2차보다 작았던 벌
        if w.any() and (~w).any():
            r["where_tc_better"] = {"arx2_median": float(np.median(Vn["arx2"][w])), "tc_median": float(np.median(Vn["tc"][w])),
                                    "arx2_median_others": float(np.median(Vn["arx2"][~w])), "tc_median_others": float(np.median(Vn["tc"][~w]))}
        if nk == "arx":
            r["per_seed_val_rms_noisefree"] = {k: L(v) for k, v in V.items()}
        if n < M:                                  # 식이 계수보다 적을 때 최소제곱 답의 성질(seed 5000)
            y = y0 + noise(5000, n, C)
            th = np.linalg.lstsq(Phi, y, rcond=None)[0]
            mn = np.linalg.pinv(Phi) @ y                     # 의사역행렬: 잔차 제곱합이 가장 작은 답 가운데 계수 제곱합이 가장 작은 답
            same = int(np.sum(np.all(Phi == Phi[0], axis=1)))  # 첫 행과 같은 행(시작 전 입력과 u[0]만 들어간 행)
            r["underdetermined_seed5000"] = {"rows_equal_first": same, "residual_max": float(np.abs(y - Phi @ th).max()),
                                             "rss": float(np.sum((y - Phi @ th) ** 2)), "diff_from_pinv": float(np.abs(th - mn).max())}
        R[nk][str(n)] = r
        v = r["val_rms_noisefree"]
        print(f"[{nk} n={n}] 검증 RMS 중앙값 " + ", ".join(f"{k} {v[k]['median']:.4f}" for k in KEYS))
        print(f"  TC<ARX2 {r['better_than_arx2']['tc']}, 리지<ARX2 {r['better_than_arx2']['ridge']}, TC<AIC {r['better_than_arx_aic']['tc']},"
              f" 가장 작은 모델 {r['best_count']}, AIC 차수 {r['aic_order_counts']}")
        print("  임펄스 RMS 오차 평균 " + ", ".join(f"{k} {r['impulse_err_mean'][k]:.4f}" for k in KEYS)
              + f", 리지 λ 최소 후보 {r['ridge_lambda']['at_smallest']}벌, TC λ 최소 후보 {r['tc_lambda']['at_smallest']}벌")
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("results.json 저장")
