"""PRBS를 4주기 되풀이해 넣고, 첫 주기를 버린 3주기 평균의 FFT 비로 주파수 응답을 잰다. i1_arx.py, i1_freq.py를 쓴다."""
import numpy as np
from i1_arx import N, Ts, clean_output, noise, prbs_input
from i1_freq import true_frf

K = np.array([k for k in range(1, N // 2) if k % 127 != 0])  # 127번째 칸(5 Hz)은 입력 성분이 0이라 뺀다
F = K / (N * Ts)                                              # 칸 간격 1/(508 × 0.05 s) = 0.0394 Hz

def frf(u, y, skip):
    """앞 skip주기를 버리고 남은 주기를 평균한 뒤 출력 FFT를 입력 FFT로 나눈다"""
    P = len(u) // N
    U = np.fft.rfft(u.reshape(P, N)[skip:].mean(axis=0))[K]
    Y = np.fft.rfft(y.reshape(P, N)[skip:].mean(axis=0))[K]
    return Y / U

if __name__ == "__main__":
    u = prbs_input(4)                                         # 508샘플 × 4주기 = 2,032샘플
    y = clean_output(u) + noise(5000, 4 * N)
    G = true_frf(F)
    one = frf(u[N:2 * N], y[N:2 * N], 0)                      # 두 번째 주기 하나
    three = frf(u, y, 1)                                      # 첫 주기를 버린 3주기 평균
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10)):
        m = (F > lo) & (F <= hi)
        e1, e3 = (np.median(np.abs(g[m] - G[m]) / np.abs(G[m])) for g in (one, three))
        print(f"{lo}~{hi} Hz 칸 {m.sum():3d}개  상대 오차 중앙값: 한 주기 {e1:.3f}, 3주기 평균 {e3:.3f}")
    i = np.argmax(np.abs(G))
    print(f"{F[i]:.3f} Hz: 참 |G| {abs(G[i]):.3f}, 한 주기 {abs(one[i]):.3f}, 3주기 평균 {abs(three[i]):.3f}")
