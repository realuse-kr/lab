"""데이터 길이 n만 바꿔 2차 ARX 계수를 500벌 추정하고, 벌 사이 표준편차와 치우침을 구한다."""
import numpy as np
from i1_arx import TRUE, clean_output, least_squares, noise
from i1_orders import random_input

LENGTHS = (64, 128, 256, 508, 1016, 2032)
SEEDS = range(5000, 5500)                                   # 500벌


def estimates(n):
    """길이 n의 데이터 500벌에서 구한 계수. 행은 벌, 열은 a1, a2, b1, b2"""
    u = random_input(1, n)                                  # 4샘플마다 -1 또는 1
    y0 = clean_output(u)                                    # 잡음 없는 출력
    return np.array([least_squares(u, y0 + noise(s, n)) for s in SEEDS])


if __name__ == "__main__":
    for n in LENGTHS:
        T = estimates(n)
        std = T.std(axis=0, ddof=1)                         # 500 - 1로 나눈 표준편차
        bias = T.mean(axis=0) - TRUE                        # 치우침 = 평균 - 참값
        print(f"n = {n:4d}  식 {n - 2:4d}개  a1 표준편차 {std[0]:.5f}  "
              f"x √n = {std[0] * np.sqrt(n):.4f}  치우침 {bias[0]:+.5f}  "
              f"범위 {T[:, 0].min():.4f} ~ {T[:, 0].max():.4f}")
