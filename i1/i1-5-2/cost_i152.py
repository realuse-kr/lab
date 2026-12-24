"""예측 오차의 제곱 평균 V를 계산하고 가장 작은 곳을 찾는다. i1_arx.py와 i1_models.py를 쓴다."""
import numpy as np
from scipy.optimize import least_squares as minimize_squares
from i1_arx import N, a, clean_output, least_squares, noise, prbs_input
from i1_models import prediction_error, stable

def cost(kind, theta, u, y):
    return np.mean(prediction_error(kind, theta, u, y) ** 2)     # k = 2부터 506개의 제곱 평균

def fit_oe(u, y, start=None):
    def errors(x):                                               # 불안정한 후보에는 큰 오차를 준다
        return prediction_error("OE", x, u, y) if stable(x) else np.full(N - 2, 1e3)
    path = [least_squares(u, y) if start is None else start]     # 시작값: ARX 모델의 추정값
    minimize_squares(errors, path[0], x_scale=[1, 1, 0.1, 0.1],
                     callback=lambda intermediate_result: path.append(intermediate_result.x.copy()))
    return path                                                  # 반복마다의 계수

if __name__ == "__main__":
    u = prbs_input()
    y = clean_output(u) + noise(5000, N)                         # ARX 모델의 가정에 맞는 잡음
    best = least_squares(u, y)                                   # 최소제곱 한 번
    for shift in (-0.02, -0.01, 0.0, 0.01, 0.02):                # a1만 옮긴다
        print(f"ARX a1 {shift:+.2f}: V = {cost('ARX', best + [shift, 0, 0, 0], u, y):.6f}")
    y = clean_output(u) + noise(5000, N, a)                      # 백색 측정 잡음
    for i, x in enumerate(fit_oe(u, y)):
        print(f"OE 반복 {i}: V = {cost('OE', x, u, y):.6f}  f1 = {x[0]:.4f}  f2 = {x[1]:.4f}")
