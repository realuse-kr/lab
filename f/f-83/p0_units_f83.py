import numpy as np

SIGMA = 0.020                                        # 출력 잡음 [V]
x_kpa = np.arange(0.0, 100.0 + 1e-9, 5.0)            # 기준 압력 21점 [kPa]
y = 0.040 * x_kpa + 0.500 + SIGMA * np.random.default_rng(8).standard_normal(x_kpa.size)

def rls(x, y, P0):
    theta, P = np.zeros(2), P0.copy()                # 초기값 θ0 = [0, 0]
    for xk, yk in zip(x, y):
        f = np.array([xk, 1.0])
        K = P @ f / (1.0 + f @ P @ f)
        theta = theta + K * (yk - f @ theta)
        P = P - np.outer(K, f @ P)
    return theta, P

for unit, x in (("kPa", x_kpa), ("MPa", x_kpa / 1000)):  # 같은 데이터, 압력 단위만 다름
    P0 = 1e4 * np.eye(2)                             # MATLAB recursiveLS 기본값과 같은 크기
    theta, P = rls(x, y, P0)
    batch = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0]
    pull = theta - batch                             # 초기값 쪽으로 끌려간 양
    guess = P @ np.linalg.solve(P0, -theta)          # RLS 결과만으로 어림한 값
    ratio = np.abs(guess) / (SIGMA * np.sqrt(np.diag(P)))
    print(f"{unit}: 게인 {100 * pull[0] / batch[0]:+.4f}%, 오프셋 {1000 * pull[1]:+.3f} mV, "
          f"어림/표준편차 {ratio[0]:.3f}, {ratio[1]:.3f}")
