import numpy as np

N, Ts = 508, 0.05                          # 한 주기의 샘플 수, 샘플링 주기 [s]
T0 = N * Ts                                # 한 주기 25.4초
k = np.arange(N)
h = np.arange(1, 61)                       # 한 주기에 들어가는 횟수. 주파수는 h / T0 [Hz]
M = len(h)
m = np.arange(1, M + 1)                    # 낮은 주파수부터 붙인 번호

def make(phase):                           # 사인파를 더하고 절댓값의 최댓값을 1로 맞춘다
    u = np.cos(2 * np.pi * np.outer(k, h) / N + phase).sum(axis=1)
    return u / np.abs(u).max()

def report(name, u):
    rms = np.sqrt(np.mean(u**2))
    amp = 2 * np.abs(np.fft.rfft(u))[h] / N        # 넣은 주파수의 진폭(모두 같다)
    print(f"{name}: 파고율 {1 / rms:5.2f}, RMS {rms:.3f}, 사인파 하나의 진폭 {amp.mean():.4f}")

print(f"주파수 {h[0] / T0:.4f}~{h[-1] / T0:.4f} Hz, 간격 {1 / T0:.4f} Hz, {M}개")
report("위상 0        ", make(np.zeros(M)))
report("무작위(seed 0)", make(np.random.default_rng(0).uniform(0, 2 * np.pi, M)))
report("Schroeder 위상", make(-np.pi * m * (m - 1) / M))
