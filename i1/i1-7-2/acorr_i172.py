"""잔차의 자기상관을 계산해 모델이 놓친 규칙이 있는지 판정한다. i1_arx.py와 i1_models.py를 쓴다."""
import numpy as np
from i1_arx import N, clean_output, noise, prbs_input, regressors
from i1_models import estimate, prediction_error

def autocorrelation(eps, lags=25):
    """m샘플 떨어진 잔차끼리 곱해 더하고, 잔차 제곱의 합으로 나눈다. m = 1~lags"""
    return np.array([eps[m:] @ eps[:-m] for m in range(1, lags + 1)]) / (eps @ eps)

def judge(r, count):
    """한계, 한계를 벗어난 지연의 개수, 규칙이 남았는지"""
    limit = 1.96 / np.sqrt(count)
    outside = int(np.sum(np.abs(r) > limit))
    return limit, outside, bool(outside >= 4 or np.max(np.abs(r)) > 2 * limit)

def residual(kind, u, y):
    if kind == "ARX1":                                   # 1차: 직전 출력과 직전 입력만 쓴다
        P, Y = regressors(u, y)
        return Y - P[:, [0, 2]] @ np.linalg.lstsq(P[:, [0, 2]], Y, rcond=None)[0]
    return prediction_error(kind, estimate(kind, u, y)[0], u, y)

if __name__ == "__main__":
    u = prbs_input()
    y = clean_output(u) + noise(5000, N)
    for name, kind in (("1차 ARX", "ARX1"), ("2차 ARX", "ARX")):
        eps = residual(kind, u, y)
        r = autocorrelation(eps)
        limit, outside, left = judge(r, len(eps))
        print(f"{name}: 잔차 {len(eps)}개, 한계 ±{limit:.4f}, r[1]~r[3] {np.round(r[:3], 3)}")
        print(f"  한계를 벗어난 지연 {outside}개, 규칙이 남았는가: {'예' if left else '아니요'}")
