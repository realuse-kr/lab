"""이산 PI 제어기와 2차 플랜트로 이루어진 서보 제어 시뮬레이션."""
import math

import numpy as np
from scipy.signal import cont2discrete

TAU1, TAU2 = 0.1, 0.02        # 플랜트 시정수 [s]
KP, KI = 2.0, 20.0            # 병렬형 PI 이득 (KI 단위 1/s)
U_MIN, U_MAX = -1.8, 1.8      # 제어 출력 제한
STEPS_PER_SEC = 1000          # 기록 간격 1 ms
CTRL_EVERY = 10               # 제어 주기 10 ms (기록 간격의 배수)
DIST_INDEX = 500              # 외란 시작 0.5 s (기록 간격 단위)
DIST = -0.2                   # 플랜트 입력에 더하는 외란
SETTLE_BAND = 0.02            # 정착 판정 폭 (step 대비)

DT = 1.0 / STEPS_PER_SEC
TS = CTRL_EVERY / STEPS_PER_SEC


def _plant():
    """상태 [y, dy/dt]의 1 ms ZOH 이산 모델. 입력이 구간 내 일정하므로 정확하다."""
    a = TAU1 * TAU2
    A = np.array([[0.0, 1.0], [-1.0 / a, -(TAU1 + TAU2) / a]])
    B = np.array([[0.0], [1.0 / a]])
    Ad, Bd, *_ = cont2discrete((A, B, np.eye(2), np.zeros((2, 1))), DT, method="zoh")
    return Ad, Bd[:, 0]


def simulate(step=1.0, t_end=1.0):
    """계단 응답을 계산해 (t, r, y, u)를 돌려준다.

    u는 제한을 거친 제어기 출력이며 외란은 포함하지 않는다.
    t_end가 1 ms의 배수가 아니면 t_end를 넘지 않는 마지막 표본까지 기록한다.
    """
    if not (t_end > 0 and math.isfinite(t_end)):
        raise ValueError("t_end must be a positive finite number")

    n = math.floor(t_end * STEPS_PER_SEC + 1e-6) + 1
    t = np.arange(n) / STEPS_PER_SEC
    r = np.full(n, float(step))
    y = np.zeros(n)
    u = np.zeros(n)

    Ad, Bd = _plant()
    x = np.zeros(2)
    integral = 0.0            # KI * (오차 적분)
    u_now = 0.0

    for k in range(n):
        y[k] = x[0]
        if k % CTRL_EVERY == 0:
            e = r[k] - y[k]
            u_raw = KP * e + integral
            u_now = min(max(u_raw, U_MIN), U_MAX)
            # 제한에 걸렸고 오차가 제한을 더 넘는 방향이면 적분을 멈춘다.
            winding_up = (u_raw > U_MAX and e > 0) or (u_raw < U_MIN and e < 0)
            if not winding_up:
                integral += KI * TS * e
        u[k] = u_now
        d = DIST if k >= DIST_INDEX else 0.0
        x = Ad @ x + Bd * (u_now + d)

    return t, r, y, u


def metrics(t, y, step):
    """외란 전 구간(t < 0.5 s)의 오버슈트 [%]와 2 % 정착 시간 [s].

    기준값은 최종 목표인 step이다. 정착 시간은 그 뒤로 구간 끝까지 계속
    step의 ±2 % 안에 머무는 첫 표본의 시각이며, 정착하지 않으면 nan이다.
    step이 0이면 비율을 정의할 수 없어 두 값 모두 nan이다.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if step == 0:
        return {"overshoot_pct": math.nan, "settling_s": math.nan}

    before = t < DIST_INDEX / STEPS_PER_SEC - DT / 2
    t, z = t[before], y[before] / step    # 음의 step도 같은 식으로 처리된다
    if z.size == 0:
        return {"overshoot_pct": math.nan, "settling_s": math.nan}

    overshoot = max(0.0, (float(z.max()) - 1.0) * 100.0)
    outside = np.flatnonzero(np.abs(z - 1.0) > SETTLE_BAND)
    first = outside[-1] + 1 if outside.size else 0
    settling = float(t[first]) if first < t.size else math.nan
    return {"overshoot_pct": overshoot, "settling_s": settling}
