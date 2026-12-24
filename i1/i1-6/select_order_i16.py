"""ARX 모델의 차수 1~20을 검증 오차로 비교해 고른다. i1_arx.py와 i1_orders.py를 쓴다."""
import numpy as np
from i1_arx import N, a, clean_output, noise, prbs_input
from i1_orders import fit_order, mean_square, random_input

START, ORDERS = 20, range(1, 21)                    # 모든 차수에서 k = 20~507의 488개를 쓴다

def validation_rms(u, y, uv, yv):
    """훈련 데이터(u, y)로 계수를 구하고 검증 데이터(uv, yv)에서 1스텝 앞 예측 오차의 RMS를 잰다"""
    return np.array([np.sqrt(mean_square(fit_order(u, y, n, START), uv, yv, n, START))
                     for n in ORDERS])

def smallest_within(rms, margin):
    """가장 작은 RMS의 (1 + margin)배 이하인 차수 가운데 가장 작은 차수"""
    return int(np.argmax(rms <= (1 + margin) * rms.min())) + 1

if __name__ == "__main__":
    u, uv = prbs_input(), random_input(2, N)        # 훈련과 검증은 입력의 순서가 다르다
    for name, C in (("ARX 가정에 맞는 잡음", [1.0]), ("백색 측정 잡음", a)):
        y = clean_output(u) + noise(5000, N, C)
        yv = clean_output(uv) + noise(6000, N, C)
        rms = validation_rms(u, y, uv, yv)
        print(name)
        print("  검증 RMS:", "  ".join(f"{n}차 {rms[n-1]:.4f}" for n in (1, 2, 3, 13, 14, 20)))
        print(f"  RMS가 가장 작은 차수 {smallest_within(rms, 0)}, 1% 기준으로 고른 차수 {smallest_within(rms, 0.01)}")
