"""F-8B.2 전체 계산: 초기 공분산과 압력 단위별 RLS와 칼만 필터의 차이, P의 비율, 표준편차 읽기."""
import json
import numpy as np

SIGMA = 0.020
p = np.arange(0.0, 100.0 + 1e-9, 5.0)
y = 0.040 * p + 0.500 + SIGMA * np.random.default_rng(8).standard_normal(p.size)

def recursive(p, y, P0, R):
    x, P, hist = np.zeros(2), P0.copy(), []
    for pk, yk in zip(p, y):
        H = np.array([pk, 1.0]); K = P @ H / (H @ P @ H + R)
        x = x + K * (yk - H @ x); P = P - np.outer(K, H @ P); hist.append(x)
    return np.array(hist), P

R, I = SIGMA**2, np.eye(2)
phi = np.column_stack([p, np.ones_like(p)])
batch = np.linalg.lstsq(phi, y, rcond=None)[0]
out = {"batch": batch.tolist(), "R": R, "rows": []}
for unit, s in (("kPa", 1.0), ("MPa", 1e-3)):
    b = batch / np.array([s, 1.0])
    for d in (1.0, 1e2, 1e4):
        a, Pa = recursive(p * s, y, d * I, 1.0)
        k1, P1 = recursive(p * s, y, d * I, R)
        k2, P2 = recursive(p * s, y, R * d * I, R)
        row = {"unit": unit, "P0_rls": d,
               "rls_vs_batch": [float(100 * (a[-1, 0] / b[0] - 1)), float(1000 * (a[-1, 1] - b[1]))],
               "kf_same_number_vs_batch": [float(100 * (k1[-1, 0] / b[0] - 1)), float(1000 * (k1[-1, 1] - b[1]))],
               "kf_scaled_max_gap": np.abs(k2 - a).max(axis=0).tolist(),
               "P_ratio_minus_R_rel": float(np.abs(P2 / Pa / R - 1).max()),
               "sqrtP_rls": np.sqrt(np.diag(Pa)).tolist(), "sqrtP_kf": np.sqrt(np.diag(P2)).tolist()}
        out["rows"].append(row); print(row)
a, Pa = recursive(p, y, I, 1.0); k1, _ = recursive(p, y, I, R); k2, _ = recursive(p, y, R * I, R)
out["traj"] = {"rls_I": a.tolist(), "kf_I": k1.tolist(), "kf_RI": k2.tolist()}
print("오프셋 21점째", a[-1], k1[-1], k2[-1])
big, Pb = recursive(p, y, 1e4 * I, 1.0); kb, Pk = recursive(p, y, R * 1e4 * I, R)
print("P0=1e4: √P_RLS", np.sqrt(np.diag(Pb)), "√P_KF", np.sqrt(np.diag(Pk)), "비", np.sqrt(np.diag(Pb) / np.diag(Pk)))
json.dump(out, open("results_f8b2.json", "w"), ensure_ascii=False, indent=1)
