"""F-8C.3: 상수 Q의 √q를 바꿔 501~1,000번째 오프셋 RMS 오차를 비교한다."""
import numpy as np
N, REPEAT, SIGMA, DRIFT = 1000, 2000, 0.020, 0.05e-3
R = SIGMA**2
p = 5.0 * np.random.default_rng(1).integers(0, 21, N)
offset = 0.500 + DRIFT * np.arange(1, N + 1)
Y = 0.040 * p + offset + SIGMA * np.random.default_rng(2).standard_normal((REPEAT, N))
for root_q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5):
    X, P, sq = np.zeros((REPEAT, 2)), 1e4 * R * np.eye(2), 0.0
    for k in range(N):
        P = P + np.diag([0.0, (root_q * 1e-3)**2]); H = np.array([p[k], 1.0]); K = P @ H / (H @ P @ H + R)
        X = X + np.outer(Y[:, k] - X @ H, K); P = P - np.outer(K, H @ P); P = (P + P.T) / 2
        if k >= 500: sq += ((X[:, 1] - offset[k])**2).mean()
    print(f"sqrt(q) {root_q:.1f} mV  offset RMS {1e3*np.sqrt(sq/500):.3f} mV")
