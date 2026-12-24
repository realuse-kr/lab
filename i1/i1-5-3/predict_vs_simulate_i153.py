"""ARX 모델과 OE 모델을 m스텝 앞 예측과 시뮬레이션으로 비교한다. i1_*.py를 쓴다."""
import numpy as np
from i1_arx import N, clean_output, noise, prbs_input
from i1_models import estimate, simulate
from i1_orders import random_input

def predict_ahead(coef, u, y, m):
    """k-m번째까지의 측정 출력만 써서 y[k]를 예측한다. coef = [a1, a2, b1, b2]"""
    a1, a2, b1, b2 = coef
    two_back, one_back = y, y                                # 첫 스텝은 측정 출력으로 시작한다
    for _ in range(m):                                       # 다음 스텝부터 앞의 예측을 넣는다
        pred = np.zeros(len(y))
        pred[2:] = -a1 * one_back[1:-1] - a2 * two_back[:-2] + b1 * u[1:-1] + b2 * u[:-2]
        two_back, one_back = one_back, pred
    return pred

def rms(err):
    return np.sqrt(np.mean(err[62:] ** 2))                   # k = 62~507의 446샘플

if __name__ == "__main__":
    C = [1, -0.8]                                            # ARMAX 모델의 가정에 맞는 잡음
    u, uv = prbs_input(), random_input(2, N)                 # 훈련 입력, 검증 입력
    y, yv = clean_output(u) + noise(5000, N, C), clean_output(uv) + noise(6000, N, C)
    arx, oe = estimate("ARX", u, y)[0], estimate("OE", u, y)[0]
    for m in (1, 2, 3, 10, 60):
        print(f"ARX {m:2d}스텝 앞 예측 오차의 RMS {rms(yv - predict_ahead(arx, uv, yv, m)):.4f}")
    print(f"ARX 시뮬레이션 오차의 RMS {rms(yv - simulate(arx, uv)):.4f}")
    print(f"OE  1스텝 앞 예측 오차 = 시뮬레이션 오차의 RMS {rms(yv - simulate(oe, uv)):.4f}")
