"""구간 길이를 바꿔 가며 무작위 입력 데이터로 주파수 응답을 재고, 0~2 Hz의 오차를 500벌로 센다."""
import numpy as np
from i1_arx import clean_output, noise
from i1_orders import random_input
from i1_freq import spectral, true_frf

n = 2032                                   # 샘플 수(0.05초 간격, 101.6초)
u = random_input(1, n)                     # 500벌 모두 같은 입력
y0 = clean_output(u)                       # 잡음 없는 출력

def evaluate(L, seeds=range(5000, 5500)):
    """구간 길이 L샘플: 추정값 500벌, 주파수, 참값, 0~2 Hz 칸 표시"""
    E = []
    for s in seeds:
        f, g = spectral(u, y0 + noise(s, n), L)  # Hann 창, 절반 겹침
        E.append(g)
    E, G = np.array(E), true_frf(f)
    return E, f, G, (f > 0) & (f <= 2)

if __name__ == "__main__":
    print("구간 길이  구간 수  칸 간격[Hz]  봉우리 평균(참)  상대 오차  치우침  흩어짐")
    for L in (64, 128, 256, 512, 1024):
        E, f, G, m = evaluate(L)
        segs = (n - L) // (L // 2) + 1
        rel = np.mean(np.abs(E - G)[:, m] / np.abs(G[m]))
        bias = np.mean(np.abs(E.mean(0) - G)[m] / np.abs(G[m]))
        spread = np.mean(np.abs(E - E.mean(0)).mean(0)[m] / np.abs(G[m]))
        peak = np.abs(E[:, m]).max(1).mean()
        print(f"{L:8d} {segs:8d} {f[1]:11.7g} {peak:9.3f}({np.abs(G[m]).max():.3f})"
              f" {rel:9.3f} {bias:7.3f} {spread:7.3f}")
