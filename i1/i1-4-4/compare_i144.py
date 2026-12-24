"""네 가지 출력 잡음 × 네 모델. a1(OE와 BJ는 f1)을 500번 추정한 편향, 표준오차, 표준편차를 구한다."""
import numpy as np
from i1_arx import N, TRUE, a, clean_output, noise, p, prbs_input
from i1_models import NAMES, color_noise, estimate

NOISE = {"ARX 잡음": lambda s: noise(s, N),                      # A(q)v = e
         "ARMAX 잡음": lambda s: noise(s, N, [1, -0.8]),         # A(q)v = (1 - 0.8q^-1)e
         "백색 측정 잡음": lambda s: noise(s, N, a),             # v = e
         "1차 색잡음": lambda s: color_noise(s, N)}              # (1 - 0.9q^-1)v = e
SEEDS = range(p["noise_first_seed"], p["noise_first_seed"] + p["repeats"])

if __name__ == "__main__":
    u = prbs_input()
    y0 = clean_output(u)                                         # 잡음 없는 출력
    for name, v in NOISE.items():
        print(name)
        for kind in NAMES:                                       # ARX, ARMAX, OE, BJ
            runs = [estimate(kind, u, y0 + v(s)) for s in SEEDS]
            a1 = np.array([x[0] for x, _ in runs])
            bias, std = a1.mean() - TRUE[0], a1.std(ddof=1)
            se = std / np.sqrt(len(a1))                          # 평균의 표준오차
            print(f"  {kind:5s} 편향 {bias:8.5f}  표준오차 {se:.5f}  표준편차 {std:.5f}")
