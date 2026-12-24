"""잔차와 입력의 상호상관을 계산해 모델이 놓친 입력이 있는지 판정한다. i1_arx.py와 i1_models.py를 쓴다."""
import numpy as np
from i1_arx import N, clean_output, noise, prbs_input
from i1_models import estimate, prediction_error

def arx_residual(u, y, delay):
    """b1 u[k-delay] + b2 u[k-delay-1]을 쓰는 2차 ARX 모델의 잔차. k = delay+1부터"""
    k = np.arange(delay + 1, N)
    P = np.column_stack([-y[k - 1], -y[k - 2], u[k - delay], u[k - delay - 1]])
    return y[k] - P @ np.linalg.lstsq(P, y[k], rcond=None)[0]

def corr(x, w, lags=25):
    """x[k]와 w[k-m]을 곱해 더하고 크기로 나눈다. m = 0~lags"""
    return np.array([x[m:] @ w[:len(w) - m] for m in range(lags + 1)]) / np.sqrt((x @ x) * (w @ w))

def cross_check(eps, u):
    """상호상관 r[0]~r[25], 보정한 한계, 한계 밖의 지연 수(m = 1~25), 규칙이 남았는지"""
    k0 = N - len(eps); w = u[k0:]                        # 잔차는 k = k0부터, w는 같은 구간의 입력
    r = np.array([eps[max(m - k0, 0):] @ u[max(k0 - m, 0):N - m] for m in range(26)])   # k-m이 0 이상인 항
    r /= np.sqrt((eps @ eps) * (w @ w))
    s = 1 + 2 * np.sum(corr(eps, eps)[1:] * corr(w, w)[1:])   # 잔차와 입력의 자기상관으로 보정
    limit, size = 1.96 * np.sqrt(s / len(eps)), np.abs(r[1:])
    return r, float(limit), int(np.sum(size > limit)), bool(np.sum(size > limit) >= 4 or size.max() > 2 * limit)

if __name__ == "__main__":
    u = prbs_input(); y = clean_output(u) + noise(5000, N)
    oe = prediction_error("OE", estimate("OE", u, y)[0], u, y)
    for name, eps in (("2차 ARX", arx_residual(u, y, 1)), ("두 샘플 늦은 ARX", arx_residual(u, y, 3)), ("2차 OE", oe)):
        r, limit, outside, left = cross_check(eps, u)
        print(f"{name}: r[1]~r[3] {np.round(r[1:4], 3) + 0}, 한계 ±{limit:.3f}, 한계 밖 {outside}개, 남았는가: {'예' if left else '아니요'}")
