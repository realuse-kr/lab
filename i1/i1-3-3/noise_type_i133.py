import numpy as np
from i1_arx import (TRUE, V_STD, a, clean_output, least_squares, noise,
                    prbs_input, regressors)

np.set_printoptions(precision=4, suppress=True, floatmode="fixed")
print("참 계수 a1, a2, b1, b2   ", TRUE)

# 1. 같은 크기(표준편차 0.14)의 두 잡음으로 데이터 길이만 늘린다
for periods in (1, 10, 100, 1000):              # PRBS 508샘플을 반복하는 횟수
    u = prbs_input(periods)
    y0 = clean_output(u)                        # 잡음 없는 출력
    fit = least_squares(u, y0 + noise(5000, len(u), C=[1.0]))    # A(q)v = e
    white = least_squares(u, y0 + noise(5000, len(u), C=a))      # v = w
    print(f"{len(u):6d}샘플 ARX에 맞는 잡음 ", fit)
    print(f"{len(u):6d}샘플 백색 측정 잡음  ", white)

# 2. 백색 측정 잡음의 이론 편향
u = prbs_input(2)
P, _ = regressors(u, clean_output(u))
P = P[-508:]                                    # 처음 상태의 영향이 사라진 한 주기
var = V_STD**2                                  # w의 분산
M = P.T @ P / 508 + var * np.diag([1, 1, 0, 0])
bias = np.linalg.solve(M, [-a[1] * var, -a[2] * var, 0, 0])
print("이론 편향                ", bias)
print("참 계수 + 이론 편향      ", TRUE + bias)
