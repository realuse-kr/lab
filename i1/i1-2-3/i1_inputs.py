"""I1-2 묶음 공통: 가상 플랜트, 입력 신호 네 가지, 잡음을 바꿔 가며 ARX 계수를 추정하는 함수."""
import json
import numpy as np
from scipy.signal import cont2discrete, lfilter, lfiltic

p = json.load(open("i1_input_params.json", encoding="utf-8"))
N, Ts, HOLD = p["N"], p["Ts_s"], p["hold_samples"]
wn, zeta = p["wn_rad_s"], p["zeta"]
b, a, _ = cont2discrete(([wn**2], [1, 2 * zeta * wn, wn**2]), Ts, "zoh")
b = b.ravel()                                   # b = [0, b1, b2], a = [1, a1, a2]


def step_input():
    """-1을 유지하다가 k = 254에서 1로 바꾸는 계단 입력"""
    return np.where(np.arange(N) < p["step_index"], -1.0, 1.0)


def random_input():
    """0.2초마다 -1과 1 중에서 무작위로 정하는 입력"""
    r = np.random.default_rng(p["random_seed"])
    return np.repeat(r.choice([-1.0, 1.0], N // HOLD), HOLD)


def prbs_bits():
    """7단 시프트 레지스터의 한 주기 127비트"""
    s, out = [1] * p["prbs_stages"], []
    t1, t2 = p["prbs_taps"]
    for _ in range(2 ** p["prbs_stages"] - 1):
        out.append(s[-1])
        s = [s[t1 - 1] ^ s[t2 - 1]] + s[:-1]
    return np.array(out)


def prbs_input():
    return np.repeat(2.0 * prbs_bits() - 1, HOLD)


def multisine_input(lines=p["multisine_lines"], schroeder=True):
    """한 주기가 N샘플인 사인파 lines개를 더하고 최댓값을 1로 맞춘다"""
    h, k = np.arange(1, lines + 1), np.arange(N)
    phase = -np.pi * h * (h - 1) / lines if schroeder else np.zeros(lines)
    u = np.cos(2 * np.pi * np.outer(k, h) / N + phase).sum(axis=1)
    return u / np.abs(u).max()


def noise(seed):
    """ARX 모델의 가정에 맞는 잡음: A(q)v = e. 앞 500샘플은 버린다"""
    e = np.random.default_rng(seed).normal(0, p["noise_e_std"], N + 500)
    return lfilter([1.0], a, e)[500:]


def clean_output(u):
    """k < 0에서 입력이 u[0]으로 유지되어 출력이 멈춰 있던 상태에서 시작한다"""
    zi = lfiltic(b, a, y=[u[0], u[0]], x=[u[0], u[0]])
    return lfilter(b, a, u, zi=zi)[0]


def regressors(u, y, n=2):
    P = np.column_stack([-y[n - i:N - i] for i in range(1, n + 1)] + [u[n - i:N - i] for i in range(1, n + 1)])
    return P, y[n:]


def estimate(u, repeats=p["repeats"], n=2):
    """잡음만 바꿔 repeats번 추정한 계수. 열 순서는 a1, a2, b1, b2"""
    y0 = clean_output(u)
    T = []
    for r in range(repeats):
        P, Y = regressors(u, y0 + noise(p["noise_first_seed"] + r), n)
        T.append(np.linalg.lstsq(P, Y, rcond=None)[0])
    return np.array(T)
