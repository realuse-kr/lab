"""F-8B 전체 계산: 21점 결과, 측정값 수에 따른 √P, 잡음을 5,000번 바꾼 반복 계산의 실제 흩어짐."""
import json
import numpy as np

G, C, SIGMA = 0.040, 0.500, 0.020
p = np.arange(0.0, 100.0 + 1e-9, 5.0)
y = G * p + C + SIGMA * np.random.default_rng(8).standard_normal(p.size)
R = SIGMA**2
M = 5000
Y = G * p + C + SIGMA * np.random.default_rng(2027).standard_normal((M, p.size))   # 반복 계산용 잡음

def run(Y, Q, Rk):
    """Y: (반복, 21). 게인 K와 P는 측정값과 무관하므로 반복 전체에 같이 쓴다."""
    X, P, hx, hs = np.zeros((Y.shape[0], 2)), 1e4 * np.eye(2), [], []
    for k, pk in enumerate(p):
        P = P + Q
        H = np.array([pk, 1.0])
        K = P @ H / (H @ P @ H + Rk)
        X = X + np.outer(Y[:, k] - X @ H, K)
        P = P - np.outer(K, H @ P)
        P = (P + P.T) / 2
        hx.append(X.copy()); hs.append(np.sqrt(np.diag(P)))
    return np.array(hx), np.array(hs)

phi = np.column_stack([p, np.ones_like(p)])
batch = np.linalg.lstsq(phi, y, rcond=None)[0]
theory = SIGMA * np.sqrt(np.diag(np.linalg.inv(phi.T @ phi)))
out = {"batch": batch.tolist(), "batch_std": theory.tolist(), "repeats": M, "cases": {}}
print("배치 최소제곱", batch, "표준편차", theory)
for name, q, rk in (("Q0_R1", 0, R), ("Q0_R4", 0, 4 * R), ("Q0.1_R1", 0.1 * R, R)):
    Q = q * np.eye(2)
    hx, hs = run(y[None, :], Q, rk)
    mx, _ = run(Y, Q, rk)
    act = mx.std(axis=1, ddof=1)
    out["cases"][name] = {"x": hx[-1, 0].tolist(), "sqrtP": hs[-1].tolist(), "actual_std": act[-1].tolist(),
                          "sqrtP_hist": hs.tolist(), "actual_hist": act.tolist(), "x_hist": hx[:, 0].tolist(),
                          "mean_err": (mx[-1].mean(axis=0) - [G, C]).tolist()}
    print(f"{name}: x {hx[-1,0]}, √P {hs[-1]}, 실제 {act[-1]}, √P/실제 {hs[-1]/act[-1]}, 평균오차 {mx[-1].mean(axis=0)-[G,C]}")
    print("   √P 게인[% of 0.040], 오프셋[mV]:", 100*hs[-1,0]/G, 1000*hs[-1,1], " 실제:", 100*act[-1,0]/G, 1000*act[-1,1])
c = out["cases"]["Q0_R1"]
print("칼만 - 배치", np.array(c["x"]) - batch)
for k in (2, 5, 11, 21):
    print(k, "x", c["x_hist"][k-1], "√P", c["sqrtP_hist"][k-1], "실제", c["actual_hist"][k-1])
json.dump(out, open("results_f8b.json", "w"), ensure_ascii=False, indent=1)
