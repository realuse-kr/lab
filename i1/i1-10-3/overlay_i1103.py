"""같은 데이터로 모델 없이 잰 주파수 응답(spectral)과 2차 ARX 모델의 주파수 응답을 구해 겹쳐 본다."""
import numpy as np
from scipy.signal import freqz
from i1_arx import Ts, a, clean_output, least_squares, noise
from i1_freq import spectral, true_frf
from i1_orders import random_input

n = 2032
u = random_input(1, n)                                # 4샘플마다 -1 또는 1
y0 = clean_output(u)                                  # 잡음 없는 출력


def overlay(seed, C):
    """C = (1,)이면 ARX 가정 잡음, C = a이면 백색 측정 잡음"""
    y = y0 + noise(seed, n, C)
    f, g_spec = spectral(u, y, 256)                   # 구간 256샘플, Hann 창, 절반 겹침
    t = least_squares(u, y)                           # a1, a2, b1, b2
    g_arx = freqz(np.r_[0, t[2:]], np.r_[1, t[:2]], worN=2 * np.pi * f * Ts)[1]
    return f, g_spec, g_arx, t


if __name__ == "__main__":
    for name, C in (("ARX 가정 잡음", (1.0,)), ("백색 측정 잡음", tuple(a))):
        f, gs, ga, t = overlay(5000, C)
        m = (f > 0) & (f <= 2)                        # 0 Hz 칸은 뺀다
        G = true_frf(f[m])
        print(f"{name}: a1 = {t[0]:.4f}, a2 = {t[1]:.4f}")
        print(f"  0~2 Hz 두 곡선의 차이 ÷ |spectral| 중앙값 {np.median(np.abs(ga[m] - gs[m]) / np.abs(gs[m])):.3f}")
        print(f"  참값과의 상대 오차 중앙값: spectral {np.median(np.abs(gs[m] - G) / np.abs(G)):.3f},"
              f" ARX {np.median(np.abs(ga[m] - G) / np.abs(G)):.3f}")
