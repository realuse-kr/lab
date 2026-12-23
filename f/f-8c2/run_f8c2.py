"""F-8C.2 전체 계산: √q별 오프셋 오차와 √P, Q를 넣는 위치 비교, 시작값 식, 이노베이션 평균, 추정 궤적."""
import json
import numpy as np

N, REPEAT, SIGMA, DRIFT = 1000, 2000, 0.020, 0.05e-3
R = SIGMA**2
p = 5.0 * np.random.default_rng(1).integers(0, 21, N)
offset = 0.500 + DRIFT * np.arange(1, N + 1)
Y = 0.040 * p + offset + SIGMA * np.random.default_rng(2).standard_normal((REPEAT, N))


def kalman(qg, qo):
    X, P, Q = np.zeros((REPEAT, 2)), 1e4 * np.eye(2), np.diag([qg**2, qo**2])
    eo, eg, tr, sp, inn = [], [], [], [], []
    for k in range(N):
        P = P + Q; H = np.array([p[k], 1.0]); K = P @ H / (H @ P @ H + R)
        v = Y[:, k] - X @ H; X = X + np.outer(v, K); P = P - np.outer(K, H @ P); P = (P + P.T) / 2
        eo.append(X[:, 1] - offset[k]); eg.append(X[:, 0] - 0.040); tr.append(X[0].copy()); sp.append(P[1, 1]); inn.append(v)
    o, g, v = 1e3 * np.array(eo)[500:], 100 / 0.040 * np.array(eg)[500:], 1e3 * np.array(inn)[500:]
    return {"mean": float(o.mean()), "std": float(np.sqrt(o.var(axis=1).mean())), "rms": float(np.sqrt((o**2).mean())),
            "sqrtP": float(1e3 * np.sqrt(np.mean(sp[500:]))), "gain_rms_pct": float(np.sqrt((g**2).mean())),
            "innov_mean_all": float(v.mean()), "innov_mean_first_run": float(v[:, 0].mean()),
            "innov_mean_spread": float(v.mean(axis=0).std())}, np.array(tr)


start = (4 * DRIFT**2 * SIGMA) ** (1 / 3)
out = {"start_sqrt_q_mV": 1e3 * start, "rows": [], "place": []}
print("시작값 √q [mV]", 1e3 * start)
for sq in (0.0, 0.05, 0.1, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 2.0, 5.0):
    r, tr = kalman(0.0, sq / 1e3); r = {"sqrt_q_mV": sq, **r}; print(r)
    if sq in (0.0, 0.6, 5.0): r["traj"] = [round(float(x), 6) for x in tr[:, 1]]
    out["rows"].append(r)
for name, qg, qo in (("offset only", 0.0, 0.6e-3), ("gain and offset", 1.2e-5, 0.6e-3)):
    r, _ = kalman(qg, qo); r = {"name": name, "sqrt_q_gain": qg, "sqrt_q_offset": qo, **r}
    out["place"].append(r); print(r)
print("1,000번 뒤 변화: 무작위 행보 표준편차", 0.05 * 1000**0.5, "mV, 일정한 변화", 0.05 * 1000, "mV")
json.dump(out, open("results_f8c2.json", "w"), ensure_ascii=False, indent=1)
