import numpy as np

N, REPEAT, SIGMA, DRIFT = 1000, 2000, 0.020, 0.05e-3   # 측정 수, 반복 수, 출력 잡음 [V], 오프셋 변화 [V/측정]
p = 5.0 * np.random.default_rng(1).integers(0, 21, N)  # 기준 압력 0~100 kPa, 5 kPa 간격에서 무작위
offset = 0.500 + DRIFT * np.arange(1, N + 1)           # 참 오프셋: 0.500 V에서 0.550 V까지
noise = SIGMA * np.random.default_rng(2).standard_normal((REPEAT, N))
Y = 0.040 * p + offset + noise                         # 행마다 잡음만 다른 데이터

def kalman(Y, Q, R=SIGMA**2):
    X, P, err = np.zeros((REPEAT, 2)), 1e4 * np.eye(2), []
    for k in range(N):
        P = P + Q                                      # 예측: F = I이므로 P만 Q만큼 커진다
        H = np.array([p[k], 1.0])
        K = P @ H / (H @ P @ H + R)                    # 갱신
        X = X + np.outer(Y[:, k] - X @ H, K)
        P = P - np.outer(K, H @ P)
        err.append(X[:, 1] - offset[k])                # 오프셋 추정 오차
    return 1000 * np.array(err)[500:]                  # 501~1,000번째 [mV]

print(f"시작값 √q = {1000 * (4 * DRIFT**2 * SIGMA) ** (1 / 3):.2f} mV")
for sq in (0.0, 0.05, 0.2, 0.6, 2.0, 5.0):             # √q [mV]
    e = kalman(Y, np.diag([0.0, (sq / 1000) ** 2]))    # 오프셋 자리에만 q를 넣는다
    print(f"√q = {sq:<4} mV: 평균 오차 {e.mean():6.2f} mV, "
          f"표준편차 {np.sqrt(e.var(axis=1).mean()):.2f} mV, RMS 오차 {np.sqrt((e**2).mean()):.2f} mV")
