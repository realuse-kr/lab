import numpy as np

G, C, SIGMA = 0.040, 0.500, 0.020                  # 참 게인 [V/kPa], 참 오프셋 [V], 잡음 [V]
x = np.arange(0.0, 100.0 + 1e-9, 5.0)              # 기준 압력 21점 [kPa]
y = G * x + C + SIGMA * np.random.default_rng(8).standard_normal(x.size)

theta = np.zeros(2)                                # 초기값 θ0 = [0, 0]
P = 1e6 * np.eye(2)                                # 초기 공분산 P0 = 10^6·I
for xk, yk in zip(x, y):                           # 측정값이 하나씩 도착한다
    f = np.array([xk, 1.0])                        # 회귀 벡터 [x_k, 1]
    K = P @ f / (1.0 + f @ P @ f)                  # 이득
    theta = theta + K * (yk - f @ theta)           # 예측 오차만큼 고친다
    P = P - np.outer(K, f @ P)                     # P 갱신

batch = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0]
print(f"RLS:  게인 {theta[0]:.6f} V/kPa, 오프셋 {theta[1]:.5f} V")
print(f"배치: 게인 {batch[0]:.6f} V/kPa, 오프셋 {batch[1]:.5f} V")
print(f"차이: 게인 {abs(theta[0] - batch[0]):.1e}, 오프셋 {abs(theta[1] - batch[1]):.1e}")
