import numpy as np

SIGMA = 0.020                                  # 출력 잡음 표준편차 [V]
p = np.arange(0.0, 100.0 + 1e-9, 5.0)          # 기준 압력 21점 [kPa]
y = 0.040 * p + 0.500 + SIGMA * np.random.default_rng(8).standard_normal(p.size)

def recursive(p, y, P0, R):                    # R = 1이면 RLS, R = σ²이면 칼만 필터(F = I, Q = 0)
    x, P, hist = np.zeros(2), P0.copy(), []
    for pk, yk in zip(p, y):
        H = np.array([pk, 1.0])
        K = P @ H / (H @ P @ H + R)
        x = x + K * (yk - H @ x)
        P = P - np.outer(K, H @ P)
        hist.append(x)
    return np.array(hist), P

R, I = SIGMA**2, np.eye(2)
rls, P_rls = recursive(p, y, I, 1.0)           # RLS, P0 = I
for name, P0 in (("칼만 P0 = I", I), ("칼만 P0 = R·I", R * I)):
    kf, P_kf = recursive(p, y, P0, R)
    gap = np.abs(kf - rls).max(axis=0)         # 21번 갱신 중 가장 큰 차이
    print(f"{name}: 21점째 오프셋 {kf[-1, 1]:.4f} V (RLS {rls[-1, 1]:.4f} V), "
          f"최대 차이 게인 {gap[0]:.1e} V/kPa, 오프셋 {gap[1]:.1e} V")
print("P 비율 (칼만 P0 = R·I) / RLS:", np.round(P_kf / P_rls, 9).ravel(), " R =", R)
