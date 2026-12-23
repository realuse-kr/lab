import numpy as np
from i1_arx import TRUE, clean_output, least_squares, noise, prbs_input

REPEATS = 500                                   # 잡음을 새로 뽑아 추정하는 횟수


def monte_carlo(c1, periods):
    """ε[k] = e[k] + c1 e[k-1]인 데이터로 계수 네 개를 500번 추정한다"""
    u = prbs_input(periods)                     # 508샘플의 입력을 periods번 반복
    y0 = clean_output(u)                        # 잡음 없는 출력
    est = np.array([least_squares(u, y0 + noise(5000 + i, len(u), (1.0, c1)))
                    for i in range(REPEATS)])
    bias = est.mean(axis=0) - TRUE              # 편향: 평균에서 참값을 뺀다
    std = est.std(axis=0, ddof=1)               # 표준편차: 평균 둘레의 퍼짐
    return bias, std, std / np.sqrt(REPEATS)    # 마지막은 평균의 표준오차


print("  c1  샘플 수   a1 편향  표준편차  표준오차")
for c1 in (-0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8):
    for periods in (1, 10):
        bias, std, se = monte_carlo(c1, periods)
        print(f"{c1:4.1f}  {508 * periods:6d}  {bias[0]:8.5f}  {std[0]:8.5f}  {se[0]:8.5f}")
