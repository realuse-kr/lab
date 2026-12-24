"""I1-3.2 묶음 공통: 가상 플랜트, PRBS 입력, 출력 잡음 v, 2차 ARX 모델의 최소제곱."""
import json
import numpy as np
from scipy.signal import cont2discrete, lfilter, lfiltic

p = json.load(open("i1_arx_params.json", encoding="utf-8"))
N, Ts, V_STD = p["N"], p["Ts_s"], p["noise_v_std"]
wn, zeta = p["wn_rad_s"], p["zeta"]
b, a, _ = cont2discrete(([wn**2], [1, 2 * zeta * wn, wn**2]), Ts, "zoh")
b = b.ravel()                                   # b = [0, b1, b2], a = [1, a1, a2]
TRUE = np.array([a[1], a[2], b[1], b[2]])


def prbs_input(periods=1):
    """7단 시프트 레지스터의 127비트를 4샘플씩 유지한 508샘플을 periods번 반복한다"""
    s, out = [1] * p["prbs_stages"], []
    t1, t2 = p["prbs_taps"]
    for _ in range(2 ** p["prbs_stages"] - 1):
        out.append(s[-1])
        s = [s[t1 - 1] ^ s[t2 - 1]] + s[:-1]
    return np.tile(np.repeat(2.0 * np.array(out) - 1, p["hold_samples"]), periods)


def clean_output(u):
    """k < 0에서 입력이 u[0]으로 유지되어 출력이 멈춰 있던 상태에서 시작한다"""
    zi = lfiltic(b, a, y=[u[0], u[0]], x=[u[0], u[0]])
    return lfilter(b, a, u, zi=zi)[0]


def e_std(C):
    """A(q)v = C(q)e에서 v의 표준편차가 V_STD가 되는 e의 표준편차"""
    h = lfilter(C, a, np.eye(1, 4000)[0])
    return V_STD / np.sqrt(np.sum(h**2))


def noise(seed, n, C=(1.0,)):
    """A(q)v = C(q)e인 출력 잡음. C = 1이면 ARX 가정, C = A이면 v = e(백색). 앞 500샘플은 버린다"""
    e = np.random.default_rng(seed).normal(0, e_std(C), n + 500)
    return lfilter(C, a, e)[500:]


def regressors(u, y):
    """k = 2부터의 식. 열 순서는 a1, a2, b1, b2"""
    P = np.column_stack([-y[1:-1], -y[:-2], u[1:-1], u[:-2]])
    return P, y[2:]


def least_squares(u, y):
    P, Y = regressors(u, y)
    return np.linalg.lstsq(P, Y, rcond=None)[0]
