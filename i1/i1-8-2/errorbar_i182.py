"""데이터 한 벌로 2차 ARX 모델 계수의 공분산, 표준오차, 95% 오차 막대를 구한다. i1_arx.py를 쓴다."""
import numpy as np
from i1_arx import N, TRUE, clean_output, noise, prbs_input, regressors

NAMES = ("a1", "a2", "b1", "b2")

def fit_with_covariance(u, y):
    """추정한 계수, 잔차의 표준편차 s, 계수의 공분산 행렬 C"""
    P, Y = regressors(u, y)                              # 행은 샘플 k, 열은 계수
    theta = np.linalg.lstsq(P, Y, rcond=None)[0]
    eps = Y - P @ theta                                  # 잔차
    s2 = eps @ eps / (len(Y) - len(theta))               # 식의 수에서 계수의 수를 뺀다
    return theta, np.sqrt(s2), s2 * np.linalg.inv(P.T @ P)

if __name__ == "__main__":
    u = prbs_input()
    y = clean_output(u) + noise(5000, N)
    theta, s, C = fit_with_covariance(u, y)
    se = np.sqrt(np.diag(C))                             # 대각 원소의 제곱근
    print(f"식 {len(y) - 2}개, s = {s:.5f}")
    for name, t, e, true in zip(NAMES, theta, se, TRUE):
        inside = "안" if abs(t - true) < 1.96 * e else "밖"
        print(f"{name}: {t:.5f} ± {1.96 * e:.5f}  표준오차 {e:.5f}  참 계수 {true:.5f} ({inside})")
    print(f"a1과 a2의 상관계수 {C[0, 1] / (se[0] * se[1]):.3f}")
