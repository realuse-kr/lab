"""ARX 모델과 ARMAX 모델의 계수 추정 비교. i1_arx.py를 쓴다."""
import numpy as np
from scipy.optimize import least_squares as minimize_squares
from scipy.signal import lfilter
from i1_arx import N, clean_output, least_squares, noise, prbs_input, regressors

def prediction_error(x, P, Y):
    """x = [a1, a2, b1, b2, c1]. err[k] = Y - P*theta - c1*err[k-1], 첫 err의 앞 값은 0"""
    return lfilter([1.0], [1.0, x[4]], Y - P @ x[:4])

def fit_armax(u, y):
    P, Y = regressors(u, y)
    start = np.append(least_squares(u, y), 0.0)              # 시작값: ARX 추정값과 c1 = 0
    limit = [np.inf] * 4 + [0.999]                           # c1만 -0.999~0.999로 제한
    return minimize_squares(prediction_error, start, args=(P, Y),
                            bounds=(np.negative(limit), limit), x_scale=[1, 1, 0.1, 0.1, 1])

if __name__ == "__main__":
    u = prbs_input()
    for c1 in (-0.8, 0.0):
        y = clean_output(u) + noise(5000, N, (1.0, c1))      # 데이터 한 벌
        P, Y = regressors(u, y)
        arx, armax = np.append(least_squares(u, y), 0.0), fit_armax(u, y).x
        print(f"데이터의 c1 = {c1}")
        for name, x in (("ARX  ", arx), ("ARMAX", armax)):
            rms = np.sqrt(np.mean(prediction_error(x, P, Y) ** 2))
            print(f"  {name} a1, a2, b1, b2, c1 = {np.round(x, 4)}  예측 오차의 RMS {rms:.4f}")
