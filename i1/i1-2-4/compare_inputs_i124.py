import numpy as np
from scipy.signal import cont2discrete, lfilter, lfiltic

N, SIGMA, k = 508, 0.02, np.arange(508)                       # 샘플 수, 백색잡음 e의 표준편차, 샘플 번호
b, a, _ = cont2discrete(([25.0], [1.0, 4.0, 25.0]), 0.05, "zoh")   # 가상 플랜트를 0.05초로 이산화
b = b.ravel()

step = np.where(k < 254, -1.0, 1.0)                           # 계단 입력
s, bits = [1] * 7, []                                         # PRBS: 7단 시프트 레지스터의 127비트
for _ in range(127):
    bits.append(s[-1])
    s = [s[6] ^ s[5]] + s[:-1]
prbs = np.repeat(2.0 * np.array(bits) - 1, 4)                 # 비트마다 4샘플(0.2초) 유지
h = np.arange(1, 61)                                          # 멀티사인: 사인파 60개, Schroeder 위상
multi = np.cos(2 * np.pi * np.outer(k, h) / N - np.pi * h * (h - 1) / 60).sum(axis=1)
multi /= np.abs(multi).max()

def estimate(u, seed):                                        # 잡음 한 벌로 a1, a2, b1, b2를 추정한다
    e = np.random.default_rng(seed).normal(0, SIGMA, N + 500)
    start = lfiltic(b, a, y=[u[0]] * 2, x=[u[0]] * 2)         # 멈춰 있던 상태에서 시작
    y = lfilter(b, a, u, zi=start)[0] + lfilter([1.0], a, e)[500:]
    P = np.column_stack([-y[1:-1], -y[:-2], u[1:-1], u[:-2]])
    return np.linalg.lstsq(P, y[2:], rcond=None)[0]

for name, u in (("계단", step), ("PRBS", prbs), ("멀티사인", multi)):
    T = np.array([estimate(u, seed) for seed in range(5000, 5500)])
    gain = (T[:, 2] + T[:, 3]) / (1 + T[:, 0] + T[:, 1])      # 정상 상태 이득
    print(name, "계수 표준편차", T.std(axis=0, ddof=1).round(4), f"이득 표준편차 {gain.std(ddof=1):.4f}")
