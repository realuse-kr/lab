"""같은 데이터로 추정한 1차, 2차 ARX 모델의 잔차를 비교한다. i1_arx.py를 쓴다."""
import numpy as np
from i1_arx import N, clean_output, noise, prbs_input

def residual(n, u, y):
    """1차나 2차 ARX 모델의 계수를 최소제곱으로 구하고 k = 2~507의 잔차를 돌려준다"""
    P = np.column_stack([-y[2 - i:N - i] for i in range(1, n + 1)]
                        + [u[2 - i:N - i] for i in range(1, n + 1)])
    coef = np.linalg.lstsq(P, y[2:], rcond=None)[0]
    return coef, y[2:] - P @ coef

def summary(r):
    """RMS, 부호가 바뀐 비율(%), 같은 부호가 가장 길게 이어진 샘플 수"""
    change = np.flatnonzero((r[1:] > 0) != (r[:-1] > 0)) + 1
    longest = np.diff(np.r_[0, change, len(r)]).max()
    return np.sqrt(np.mean(r**2)), 100 * len(change) / (len(r) - 1), longest

if __name__ == "__main__":
    u = prbs_input()
    y = clean_output(u) + noise(5000, N)
    for n in (1, 2):
        r = residual(n, u, y)[1]
        print("%d차: RMS %.4f  부호가 바뀐 비율 %.1f%%  가장 긴 같은 부호 %d샘플" % (n, *summary(r)))
    y[300] += 0.15                              # 측정값 하나를 크게 만든다
    r = residual(2, u, y)[1]
    print("y[300]을 바꾼 2차: RMS %.4f" % summary(r)[0])
    print("k = 299~303의 잔차", np.round(r[297:302], 3))
