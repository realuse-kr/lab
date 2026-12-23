import numpy as np
N, REPEAT, SIGMA, DRIFT = 1000, 2000, 0.020, 0.05e-3   # 측정 수, 반복 수, 출력 잡음 [V], 오프셋 변화 [V/측정]
LAM, Q = 0.98, np.diag([0.0, 0.6e-3**2])               # 망각계수, 오프셋에만 넣은 상수 Q
p = 5.0 * np.random.default_rng(1).integers(0, 21, N)  # 기준 압력 0~100 kPa, 5 kPa 간격에서 무작위
hold = p.copy(); hold[500:800] = 50.0                  # 501~800번째 압력만 50 kPa로 고정
true = np.stack([np.full(N, 0.040), 0.500 + DRIFT * np.arange(1, N + 1)], 1)  # 참 게인, 참 오프셋
noise = SIGMA * np.random.default_rng(2).standard_normal((REPEAT, N))

def estimate(p, method):
    X, P, err, sp = np.zeros((REPEAT, 2)), 1e4 * np.eye(2), [], []
    if method != "λ RLS": P = SIGMA**2 * P             # R = σ²에 맞춘 초기 공분산
    for k in range(N):
        H = np.array([p[k], 1.0]); y = true[k] @ H + noise[:, k]
        if method == "λ RLS":
            K = P @ H / (LAM + H @ P @ H); P = (P - np.outer(K, H @ P)) / LAM
        else:
            P = P + (Q if method == "상수 Q" else (1 / LAM - 1) * P)
            K = P @ H / (SIGMA**2 + H @ P @ H); P = P - np.outer(K, H @ P)
        X = X + np.outer(y - X @ H, K); err.append(X - true[k]); sp.append(np.sqrt(P[1, 1]))
    return np.array(err) * [100 / 0.040, 1000], np.array(sp) * 1000  # 게인 [%], 오프셋 [mV], √P [mV]

rms = lambda e: np.sqrt((e**2).mean())
diff = estimate(p, "λ RLS")[0] - estimate(p, "비례 Q")[0]
print(f"λ RLS와 비례 Q의 오프셋 차이: 최대 {abs(diff[..., 1]).max():.0e} mV")
for m in ("λ RLS", "상수 Q"):
    e, (h, sp) = estimate(p, m)[0][500:], estimate(hold, m)
    sp = sp * (SIGMA if m == "λ RLS" else 1)           # λ RLS의 P에는 σ²를 곱해 단위를 맞춘다
    print(f"{m}: 오프셋 {rms(e[..., 1]):.2f} mV, 게인 {rms(e[..., 0]):.3f} % | 압력 고정: √P {sp[499]:.1f} → {sp[799]:.1f} mV, "
          f"801~820번째 오프셋 {rms(h[800:820, :, 1]):.1f} mV")
