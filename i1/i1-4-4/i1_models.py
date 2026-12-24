"""I1-4.2 묶음 공통: 네 가지 모델 구조의 1스텝 앞 예측 오차와 계수 추정. 계수는 모두 k = 2부터의 예측 오차로 정한다."""
import numpy as np
from scipy.optimize import least_squares as minimize_squares
from scipy.signal import lfilter, lfiltic
from i1_arx import V_STD, a, b, least_squares, regressors

# 계수의 순서: 앞의 네 개는 분모(a1, a2 또는 f1, f2)와 b1, b2, 다섯째는 잡음 계수
NAMES = {"ARX": "a1 a2 b1 b2", "ARMAX": "a1 a2 b1 b2 c1", "OE": "f1 f2 b1 b2", "BJ": "f1 f2 b1 b2 d1"}


def color_noise(seed, n, d1=-0.9):
    """D(q)v = e, D(q) = 1 + d1 q^-1인 출력 잡음. v의 표준편차는 V_STD. 앞 500샘플은 버린다"""
    e = np.random.default_rng(seed).normal(0, V_STD * np.sqrt(1 - d1**2), n + 500)
    return lfilter([1.0], [1.0, d1], e)[500:]


def simulate(theta, u):
    """입력만으로 계산한 출력. k < 0에서 입력이 u[0]으로 유지되어 출력이 멈춰 있던 상태에서 시작한다"""
    den, num = np.r_[1.0, theta[:2]], np.r_[0.0, theta[2:4]]
    y0 = u[0] * num.sum() / den.sum()
    return lfilter(num, den, u, zi=lfiltic(num, den, y=[y0, y0], x=[u[0], u[0]]))[0]


def prediction_error(kind, theta, u, y):
    """k = 2부터의 1스텝 앞 예측 오차"""
    if kind in ("ARX", "ARMAX"):
        P, Y = regressors(u, y)
        r = Y - P @ theta[:4]
        return r if kind == "ARX" else lfilter([1.0], [1.0, theta[4]], r)
    w = y - simulate(theta, u)                  # 출력 잡음 v의 추정값
    return w[2:] if kind == "OE" else w[2:] + theta[4] * w[1:-1]


def stable(theta):
    return np.all(np.abs(np.roots(np.r_[1.0, theta[:2]])) < 0.999)


def estimate(kind, u, y, start=None):
    """계수와 예측 오차를 계산한 횟수를 돌려준다. 분모가 불안정한 후보는 큰 오차를 주어 버린다"""
    if kind == "ARX":
        return least_squares(u, y), 1
    extra = [] if kind == "OE" else [0.0]
    x0 = np.r_[least_squares(u, y) if start is None else start, extra]
    count = [0]

    def f(x):
        count[0] += 1
        if kind != "ARMAX" and not stable(x):
            return np.full(len(y) - 2, 1e3)
        return prediction_error(kind, x, u, y)
    lim = np.r_[[np.inf] * 4, [0.999] * len(extra)]
    s = minimize_squares(f, x0, bounds=(-lim, lim), x_scale=np.r_[1, 1, 0.1, 0.1, [1.0] * len(extra)])
    return s.x, count[0]
