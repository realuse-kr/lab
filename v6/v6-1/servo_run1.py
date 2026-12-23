"""2차 플랜트 + 이산 PI 서보 제어 시뮬레이션 (requirements.md REQ-01 ~ REQ-10)."""
import numpy as np
from scipy.signal import cont2discrete

TAU1, TAU2 = 0.1, 0.02      # 플랜트 시정수 [s]
KP, KI = 2.0, 20.0          # 병렬형 PI: u = KP*e + KI*∫e dt
U_MAX = 1.8                 # 제어 출력 제한 (±)
DT = 1e-3                   # 기록 간격 [s]
CTRL_EVERY = 10             # 제어 주기 = 10 * DT = 10 ms
TS = CTRL_EVERY * DT
T_DIST, DIST = 0.5, -0.2    # 외란 시작 시각 [s], 크기
K_DIST = round(T_DIST / DT)
SETTLE_BAND = 0.02


def _plant():
    """상태 [y, dy/dt]의 플랜트를 DT 간격 ZOH로 이산화한다(구간 입력이 일정하므로 오차가 없다)."""
    a = TAU1 * TAU2
    A = np.array([[0.0, 1.0], [-1.0 / a, -(TAU1 + TAU2) / a]])
    B = np.array([[0.0], [1.0 / a]])
    Ad, Bd, *_ = cont2discrete((A, B, np.eye(2), np.zeros((2, 1))), DT, "zoh")
    return Ad, Bd[:, 0]


def simulate(step=1.0, t_end=1.0):
    """(t, r, y, u)를 돌려준다. u는 제한 후 제어 출력이며 외란은 포함하지 않는다.

    t_end가 1 ms의 배수가 아니면 t_end를 넘지 않는 마지막 1 ms 시점까지 기록한다.
    """
    if not (np.isfinite(t_end) and t_end > 0):
        raise ValueError("t_end must be a positive finite number")

    n = int(np.floor(t_end / DT + 1e-9)) + 1
    t = np.arange(n) / 1000.0
    r = np.full(n, float(step))
    y = np.zeros(n)
    u = np.zeros(n)

    Ad, Bd = _plant()
    x = np.zeros(2)
    integ = 0.0             # 적분항 KI*∫e dt
    u_hold = 0.0
    for k in range(n):
        y[k] = x[0]
        if k % CTRL_EVERY == 0:
            e = r[k] - y[k]
            u_raw = KP * e + integ
            u_hold = min(max(u_raw, -U_MAX), U_MAX)
            # 제한에 걸렸고 오차가 제한을 더 넘는 방향이면 적분 정지
            winding_up = (u_raw >= U_MAX and e > 0) or (u_raw <= -U_MAX and e < 0)
            if not winding_up:
                integ += KI * TS * e
        u[k] = u_hold
        x = Ad @ x + Bd * (u_hold + (DIST if k >= K_DIST else 0.0))
    return t, r, y, u


def metrics(t, y, step):
    """외란 전 구간(t < 0.5 s)의 오버슈트 [%]와 2 % 정착 시간 [s].

    기준은 목표값 step이다. 구간 끝까지 ±2 % 안에 머물지 못하면 settling_s는 nan이다.
    """
    if step == 0:
        raise ValueError("step must be nonzero")
    t = np.asarray(t, dtype=float)
    pre = t < T_DIST - DT / 2
    t = t[pre]
    yn = np.asarray(y, dtype=float)[pre] / step
    if t.size == 0:
        raise ValueError("no samples before the disturbance")

    outside = np.flatnonzero(np.abs(yn - 1.0) > SETTLE_BAND)
    if outside.size == 0:
        settling = float(t[0])
    elif outside[-1] == t.size - 1:
        settling = float("nan")
    else:
        settling = float(t[outside[-1] + 1])
    return {
        "overshoot_pct": float(max(0.0, yn.max() - 1.0) * 100.0),
        "settling_s": settling,
    }
