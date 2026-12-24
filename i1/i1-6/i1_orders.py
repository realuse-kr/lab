"""I1-5.3 묶음 공통: 검증 데이터의 입력, n차 ARX 모델의 최소제곱과 예측 오차."""
import numpy as np
from i1_arx import p


def random_input(seed, n):
    """4샘플(0.2초)마다 -1과 1 중에서 무작위로 정하는 입력. 훈련에 쓴 PRBS와 순서가 다르다"""
    r = np.random.default_rng(seed)
    hold = p["hold_samples"]
    return np.repeat(r.choice([-1.0, 1.0], n // hold), hold)


def rows(u, y, n, start):
    """k = start부터의 식. 과거 출력 n개와 과거 입력 n개를 쓴다"""
    N = len(y)
    P = np.column_stack([-y[start - i:N - i] for i in range(1, n + 1)]
                        + [u[start - i:N - i] for i in range(1, n + 1)])
    return P, y[start:]


def fit_order(u, y, n, start):
    P, Y = rows(u, y, n, start)
    return np.linalg.lstsq(P, Y, rcond=None)[0]


def mean_square(theta, u, y, n, start):
    """1스텝 앞 예측 오차의 제곱 평균"""
    P, Y = rows(u, y, n, start)
    return np.mean((Y - P @ theta) ** 2)
