"""I1-6.3 묶음 공통: 차수마다 같은 488개 식으로 계산하는 K겹 교차검증."""
import numpy as np
from i1_orders import rows

START, MAX_ORDER = 20, 20                       # k = 20~507의 488개 식, 차수 1~20


def fold_index(m, K, shuffle_seed=None):
    """식 m개를 K묶음으로 나눈다. shuffle_seed가 없으면 시간 순서대로 이어진 묶음"""
    order = np.arange(m)
    if shuffle_seed is not None:
        order = np.random.default_rng(shuffle_seed).permutation(m)
    return np.array_split(order, K)


def cv_mean_square(u, y, n, K, shuffle_seed=None):
    """한 묶음을 빼고 추정한 계수로 뺀 묶음을 예측한다. K번의 오차 제곱을 모두 모은 평균"""
    P, Y = rows(u, y, n, START)
    total = 0.0
    for hold in fold_index(len(Y), K, shuffle_seed):
        keep = np.setdiff1d(np.arange(len(Y)), hold)
        theta = np.linalg.lstsq(P[keep], Y[keep], rcond=None)[0]
        total += np.sum((Y[hold] - P[hold] @ theta) ** 2)
    return total / len(Y)
