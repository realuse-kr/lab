"""백색 측정 잡음이 더해진 데이터로 ARX 모델과 OE 모델의 계수를 추정한다. i1_arx.py를 쓴다."""
import numpy as np
from scipy.optimize import least_squares as minimize_squares
from scipy.signal import lfilter, lfiltic
from i1_arx import N, a, clean_output, least_squares, noise, prbs_input

def simulate(theta, u):
    """x[k] = -f1 x[k-1] - f2 x[k-2] + b1 u[k-1] + b2 u[k-2]. 과거 값도 시뮬레이션 출력 x이다"""
    F, B = np.r_[1.0, theta[:2]], np.r_[0.0, theta[2:4]]
    x0 = u[0] * B.sum() / F.sum()                       # 시작 전에는 출력이 멈춰 있었다
    return lfilter(B, F, u, zi=lfiltic(B, F, [x0, x0], [u[0], u[0]]))[0]

def output_error(theta, u, y):
    if np.any(np.abs(np.roots(np.r_[1.0, theta[:2]])) >= 0.999):
        return np.full(len(y) - 2, 1e3)                 # 발산하는 후보는 큰 오차를 주어 버린다
    return (y - simulate(theta, u))[2:]                 # 측정 출력 - 시뮬레이션 출력

def fit_oe(u, y):
    start = least_squares(u, y)                         # 시작값: ARX 모델의 추정값
    return minimize_squares(output_error, start, args=(u, y), x_scale=[1, 1, 0.1, 0.1]).x

if __name__ == "__main__":
    u = prbs_input()
    y = clean_output(u) + noise(5000, N, a)             # C = A이면 표준편차 0.14의 백색잡음
    for name, theta in (("ARX", least_squares(u, y)), ("OE ", fit_oe(u, y))):
        rms = np.sqrt(np.mean((y - simulate(theta, u))[2:] ** 2))
        print(name, *(f"{c:8.4f}" for c in theta), f"  시뮬레이션 오차의 RMS {rms:.4f}")
