"""I1-7.4 모델 다섯 개: 계수 추정, 1스텝 앞 예측 오차, 계단 응답."""
import numpy as np
from scipy.signal import lfilter
from i1_models import estimate, prediction_error

# 이름: (과거 출력의 개수, 과거 입력의 개수, 첫 입력 지연). None은 2차 OE 모델
MODELS = {"기준 모델": (2, 2, 1), "① 낮은 차수": (1, 1, 1), "② 늦은 입력 지연": (2, 2, 2),
          "③ 잡음 모델 없음": None, "④ 지나친 차수": (10, 10, 1)}


def first_input_delay(order):
    return 1 if order is None else order[2]


def equations(order, u, y, start):
    """k = start부터의 식"""
    na, nb, nk = order
    k = np.arange(start, len(y))
    return np.column_stack([-y[k - i] for i in range(1, na + 1)] + [u[k - nk - j] for j in range(nb)]), y[k]


def fit(order, u, y):
    """계수, 잔차, 잔차가 시작하는 샘플 번호"""
    if order is None:
        theta = estimate("OE", u, y)[0]
        return theta, prediction_error("OE", theta, u, y), 2
    na, nb, nk = order
    start = max(2, na, nk + nb - 1)
    P, Y = equations(order, u, y, start)
    theta = np.linalg.lstsq(P, Y, rcond=None)[0]
    return theta, Y - P @ theta, start


def errors(order, theta, u, y, start=10):
    """계수를 바꾸지 않고 다른 데이터에서 계산한 1스텝 앞 예측 오차"""
    if order is None:
        return prediction_error("OE", theta, u, y)[start - 2:]
    P, Y = equations(order, u, y, start)
    return Y - P @ theta


def step_response(order, theta, n=100):
    """출력이 0에서 멈춘 상태에서 k = 0부터 입력이 1인 응답"""
    na, _, nk = order or (2, 2, 1)
    return lfilter(np.r_[np.zeros(nk), theta[na:]], np.r_[1.0, theta[:na]], np.ones(n))
