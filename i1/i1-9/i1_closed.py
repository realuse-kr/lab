"""I1-9 묶음 공통: 비례 제어기로 피드백을 건 가상 플랜트와 간접법. i1_arx.py, i1_models.py를 쓴다."""
import numpy as np
from i1_arx import TRUE, prbs_input
from i1_models import estimate

KP = 1.0                                        # 비례 이득
R_AMP = 0.3                                     # 기준 신호(PRBS)의 크기


def reference(periods=1):
    """기준 신호 r. 피드백이 없는 비교 조건에서는 같은 신호를 플랜트 입력으로 바로 넣는다"""
    return R_AMP * prbs_input(periods)


def closed_loop(r, v, kp=KP):
    """u[k] = kp(r[k] - y[k]), y[k] = 잡음 없는 출력 x[k] + v[k].
    k < 0에서는 r이 r[0]으로 유지되고 v = 0이며 u와 x가 멈춰 있던 정상상태에서 시작한다"""
    a1, a2, b1, b2 = TRUE
    g = (b1 + b2) / (1 + a1 + a2)               # 플랜트의 정상상태 이득
    u0 = kp * r[0] / (1 + kp * g)
    x1 = x2 = g * u0
    u1 = u2 = u0
    u, y = np.zeros(len(r)), np.zeros(len(r))
    for k in range(len(r)):
        x = -a1 * x1 - a2 * x2 + b1 * u1 + b2 * u2
        y[k] = x + v[k]
        u[k] = kp * (r[k] - y[k])
        x1, x2, u1, u2 = x, x1, u[k], u1
    return u, y


def indirect(r, y, kp=KP):
    """r에서 y까지의 2차 OE 모델(f1, f2, b1, b2)을 구하고 제어기 이득으로 플랜트 계수 a1, a2, b1, b2를 되짚는다"""
    f1, f2, c1, c2 = estimate("OE", r, y)[0]
    return np.array([f1 - c1, f2 - c2, c1 / kp, c2 / kp])
