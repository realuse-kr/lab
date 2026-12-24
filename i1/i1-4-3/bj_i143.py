"""색잡음이 섞인 데이터 한 벌을 OE 모델과 BJ 모델로 추정한다. i1_arx.py와 i1_models.py를 쓴다."""
import numpy as np
from i1_arx import N, clean_output, prbs_input
from i1_models import color_noise, estimate, simulate

def split(theta, d1, u, y):
    """측정 출력을 플랜트 출력 x, 출력 잡음의 추정값 v, 1스텝 앞 예측 오차 err로 나눈다"""
    x = simulate(theta, u)                       # x = B/F u, 입력만으로 계산
    v = y - x
    pred = x[2:] - d1 * v[1:-1]                  # k = 2부터의 1스텝 앞 예측
    return x, v, pred, y[2:] - pred

if __name__ == "__main__":
    u = prbs_input()
    y = clean_output(u) + color_noise(5000, N)   # 잡음의 참 계수 d1 = -0.9
    for kind in ("OE", "BJ"):
        t = estimate(kind, u, y)[0]
        d1 = t[4] if kind == "BJ" else 0.0       # d1 = 0이면 OE 모델
        x, v, pred, err = split(t[:4], d1, u, y)
        lag1 = err[1:] @ err[:-1] / (err @ err)
        print(f"{kind} f1, f2, b1, b2 = {np.round(t[:4], 4)}, d1 = {d1:.4f}")
        print(f"   예측 오차의 RMS {np.sqrt(np.mean(err**2)):.4f}, 이웃 상관 {lag1:.3f}")
    print("BJ 모델의 예측: k, x[k], v[k-1], 예측, 측정, 예측 오차")
    for k in (2, 3, 4):
        print("  ", k, *(f"{q:.4f}" for q in (x[k], v[k - 1], pred[k - 2], y[k], err[k - 2])))
