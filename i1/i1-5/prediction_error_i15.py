"""계수를 정해 놓고 1스텝 앞 예측 오차를 계산한다. i1_arx.py를 쓴다."""
import numpy as np
from i1_arx import N, TRUE, clean_output, noise, prbs_input

def prediction_errors(coef, u, y, c1=0.0):
    """coef = [a1, a2, b1, b2]. c1 = 0이면 ARX, 아니면 ARMAX 모델이다"""
    a1, a2, b1, b2 = coef
    err = np.zeros(len(y))                                   # 처음 두 값은 0으로 둔다
    for k in range(2, len(y)):                               # k-1까지의 값만 쓴다
        predicted = (-a1 * y[k-1] - a2 * y[k-2] + b1 * u[k-1] + b2 * u[k-2]
                     + c1 * err[k-1])
        err[k] = y[k] - predicted                            # 측정값 - 예측값
    return err

if __name__ == "__main__":
    u = prbs_input()
    y = clean_output(u) + noise(5000, N)                     # ARX 모델의 가정에 맞는 잡음
    err = prediction_errors(TRUE, u, y)
    for k in (2, 3, 4):
        print(f"k = {k}: 측정 {y[k]:.5f}  예측 {y[k] - err[k]:.5f}  예측 오차 {err[k]:8.5f}")
    for scale in (0.99, 1.0, 1.01):                          # a1만 바꾼다
        x = prediction_errors(TRUE * [scale, 1, 1, 1], u, y)[2:]
        print(f"a1의 {scale:.2f}배: 예측 오차의 RMS {np.sqrt(np.mean(x**2)):.4f}")
