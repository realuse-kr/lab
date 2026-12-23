"""PI 서보 제어 시뮬레이션 (requirements.md REQ-01 ~ REQ-10)."""
import math

import numpy as np
from scipy.signal import cont2discrete

TAU1, TAU2 = 0.1, 0.02      # 플랜트 시정수 [s]
KP, KI = 2.0, 20.0          # 병렬형 PI 이득 (KI [1/s])
U_MAX = 1.8                 # 제어 출력 제한
DT = 0.001                  # 기록 간격 [s]
CTRL_STEPS = 10             # 제어 주기 = 10 ms
TS = CTRL_STEPS * DT
DIST_STEP = 500             # 외란 시작 = 0.5 s
DIST = -0.2                 # 플랜트 입력 외란
SETTLE_BAND = 0.02


def _plant():
    """상태 [y, dy/dt]의 1 ms 이산 모델. 입력이 구간 내 일정하므로 ZOH는 정확하다."""
    a0 = 1.0 / (TAU1 * TAU2)
    a1 = (TAU1 + TAU2) * a0
    A = np.array([[0.0, 1.0], [-a0, -a1]])
    B = np.array([[0.0], [a0]])
    Ad, Bd, *_ = cont2discrete((A, B, np.eye(2), np.zeros((2, 1))), DT, method="zoh")
    return Ad, Bd[:, 0]


def simulate(step=1.0, t_end=1.0):
    """계단 응답을 계산해 (t, r, y, u)를 돌려준다.

    u는 제한을 거친 제어 출력이며 외란은 포함하지 않는다.
    t_end가 1 ms의 배수가 아니면 t_end를 넘지 않는 마지막 격자점까지 기록한다.
    """
    if not (math.isfinite(t_end) and t_end > 0):
        raise ValueError("t_end must be a finite value greater than 0")

    n = int(math.floor(t_end / DT + 1e-9))
    t = np.arange(n + 1) / 1000.0
    r = np.full(n + 1, float(step))
    y = np.empty(n + 1)
    u = np.empty(n + 1)

    Ad, Bd = _plant()
    x = np.zeros(2)
    integral = 0.0          # 적분항 (KI가 곱해진 값)
    uk = 0.0
    for k in range(n + 1):
        y[k] = x[0]
        if k % CTRL_STEPS == 0:
            e = r[k] - y[k]
            v = KP * e + integral
            uk = min(max(v, -U_MAX), U_MAX)
            # 제한에 걸렸고 오차가 제한을 더 넘는 방향이면 적분 정지
            if not ((v >= U_MAX and e > 0) or (v <= -U_MAX and e < 0)):
                integral += KI * TS * e     # 전진 오일러: 다음 실행부터 반영
        u[k] = uk
        d = DIST if k >= DIST_STEP else 0.0
        x = Ad @ x + Bd * (uk + d)
    return t, r, y, u


def metrics(t, y, step):
    """외란 전 구간(t < 0.5 s)의 오버슈트 [%]와 2 % 정착 시간 [s].

    기준값은 step이다. 정착 시간은 이후 구간 끝까지 ±2 % 안에 머무는 첫 기록
    시각이며, 구간 안에서 정착하지 않으면 nan이다.
    """
    if step == 0:
        raise ValueError("step must be nonzero")
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    pre = t < DIST_STEP * DT - 1e-9
    if not pre.any():
        raise ValueError("no samples before the disturbance")
    t = t[pre]
    z = y[pre] / step       # 음의 계단도 같은 식으로 처리

    overshoot = max(0.0, (float(z.max()) - 1.0) * 100.0)
    outside = np.flatnonzero(np.abs(z - 1.0) > SETTLE_BAND)
    if outside.size == 0:
        settling = float(t[0])
    elif outside[-1] == len(t) - 1:
        settling = float("nan")
    else:
        settling = float(t[outside[-1] + 1])
    return {"overshoot_pct": overshoot, "settling_s": settling}
