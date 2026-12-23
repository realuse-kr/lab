"""F-8C 전체 계산: 망각계수별 오프셋·게인 오차, 근사식과의 비교, 한 번 실행한 추정 궤적."""
import json
import numpy as np

N, REPEAT, SIGMA, DRIFT = 1000, 2000, 0.020, 0.05e-3
p = 5.0 * np.random.default_rng(1).integers(0, 21, N)
offset = 0.500 + DRIFT * np.arange(1, N + 1)
Y = 0.040 * p + offset + SIGMA * np.random.default_rng(2).standard_normal((REPEAT, N))


def rls(lam):
    X, P = np.zeros((REPEAT, 2)), 1e4 * np.eye(2)
    eo, eg, tr, sp = [], [], [], []
    for k in range(N):
        H = np.array([p[k], 1.0]); K = P @ H / (lam + H @ P @ H)
        X = X + np.outer(Y[:, k] - X @ H, K); P = (P - np.outer(K, H @ P)) / lam; P = (P + P.T) / 2
        eo.append(X[:, 1] - offset[k]); eg.append(X[:, 0] - 0.040); tr.append(X[0].copy()); sp.append(np.sqrt(P[1, 1]))
    return 1e3 * np.array(eo), 100 / 0.040 * np.array(eg), np.array(tr), np.array(sp)


c = 1 + p.mean()**2 / p.var()          # 게인도 함께 추정해 오프셋 분산이 커지는 배율
out = {"var_factor": c, "p_mean": p.mean(), "p_std": p.std(), "rows": []}
print("압력 평균", p.mean(), "표준편차", p.std(), "분산 배율", c)
for lam in (1.0, 0.998, 0.995, 0.99, 0.985, 0.98, 0.975, 0.97, 0.95, 0.9):
    o, g, tr, sp = rls(lam); w = o[500:]; wg = g[500:]
    row = {"lam": lam, "mean": float(w.mean()), "std": float(np.sqrt(w.var(axis=1).mean())),
           "rms": float(np.sqrt((w**2).mean())), "last_mean": float(o[-1].mean()),
           "last_rms": float(np.sqrt((o[-1]**2).mean())), "gain_rms_pct": float(np.sqrt((wg**2).mean()))}
    if lam < 1:
        row["lag_formula"] = -1e3 * DRIFT * lam / (1 - lam)
        row["std_formula"] = 1e3 * SIGMA * np.sqrt(c * (1 - lam) / (1 + lam))
        row["sigma_sqrt_P_over_2"] = float(1e3 * SIGMA * np.sqrt((sp[500:]**2).mean() / 2))
        row["weight_after_50"] = lam**50
    if lam in (1.0, 0.98, 0.9): row["traj"] = [round(float(v), 6) for v in tr[:, 1]]
    out["rows"].append(row); print({k: v for k, v in row.items() if k != "traj"})
M = (c * SIGMA**2 / (4 * DRIFT**2)) ** (1 / 3)
print("근사 최적 기억 길이", M, "λ", 1 - 1 / M); out["opt_memory"] = M
print("허용 평균 오차 2.5 mV: λ = e/(e+d) =", 2.5 / 2.55)
json.dump(out, open("results_f8c.json", "w"), ensure_ascii=False, indent=1)
