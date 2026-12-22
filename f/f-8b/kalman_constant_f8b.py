import numpy as np

SIGMA = 0.020                                  # 출력 잡음 표준편차 [V]
p = np.arange(0.0, 100.0 + 1e-9, 5.0)          # 기준 압력 21점 [kPa]
y = 0.040 * p + 0.500 + SIGMA * np.random.default_rng(8).standard_normal(p.size)

def kalman(p, y, Q, R):
    x, P = np.zeros(2), 1e4 * np.eye(2)        # 상태 x = [게인, 오프셋]
    F = np.eye(2)                              # 상태가 변하지 않는다
    for pk, yk in zip(p, y):
        x, P = F @ x, F @ P @ F.T + Q          # 예측
        H = np.array([pk, 1.0])                # 측정값 = 게인 × 압력 + 오프셋
        K = P @ H / (H @ P @ H + R)            # 칼만 이득
        x = x + K * (yk - H @ x)               # 측정 갱신
        P = P - np.outer(K, H @ P)
    return x, P

R = SIGMA**2
for name, Q, Rk in (("Q = 0, R = σ²", 0.0, R), ("Q = 0, R = 4σ²", 0.0, 4 * R),
                    ("Q = 0.1σ²·I, R = σ²", 0.1 * R, R)):
    x, P = kalman(p, y, Q * np.eye(2), Rk)
    s = np.sqrt(np.diag(P))
    print(f"{name}: 게인 {x[0]:.6f} V/kPa (√P {s[0]:.6f}), 오프셋 {x[1]:.4f} V (√P {1000 * s[1]:.2f} mV)")
