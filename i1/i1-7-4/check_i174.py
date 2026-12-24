"""한 벌의 데이터로 만든 모델 다섯 개를 잔차의 자기상관과 입력과의 상호상관으로 검사한다."""
import numpy as np
from i1_arx import N, clean_output, noise, prbs_input
from models_i174 import MODELS, first_input_delay, fit

def autocorrelation(x, lags=25):
    return np.array([x[m:] @ x[:-m] for m in range(1, lags + 1)]) / (x @ x)

def left(r, limit):                                  # 규칙이 남았는가
    return bool(np.sum(np.abs(r) > limit) >= 4 or np.max(np.abs(r)) > 2 * limit)

def check(eps, start, u, lags=25):                   # eps는 k = start부터의 잔차
    auto, w = autocorrelation(eps, lags), u[start:]
    cross = np.array([eps[max(m - start, 0):] @ u[max(start - m, 0):len(u) - m] for m in range(lags + 1)])
    cross = cross / np.sqrt((eps @ eps) * (w @ w))
    limit = 1.96 / np.sqrt(len(eps))
    wide = limit * np.sqrt(1 + 2 * auto @ autocorrelation(w, lags))
    return auto, cross, limit, wide, left(auto, limit), left(cross[1:], wide)  # 지연 0은 판정하지 않는다

def read(auto_left, cross_left, cross, delay):       # delay는 모델의 첫 입력 지연
    if cross_left:
        return "입력 지연" if np.argmax(np.abs(cross)) < delay else "차수"
    return "잡음 모델" if auto_left else "남은 규칙 없음"

if __name__ == "__main__":
    u = prbs_input(); y = clean_output(u) + noise(5000, N)
    for name, order in MODELS.items():
        auto, cross, limit, wide, a, c = check(*fit(order, u, y)[1:], u)
        print(f"{name}: 자기상관 {'남음' if a else '없음'}, 상호상관 {'남음' if c else '없음'}"
              f"(지연 {np.argmax(np.abs(cross))}에서 최대) → {read(a, c, cross, first_input_delay(order))}")
