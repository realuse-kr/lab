"""AIC와 5겹 교차검증이 고른 두 차수를 새 검증 데이터에서 비교한다. i1_*.py를 쓴다."""
import numpy as np
from scipy.signal import lfilter, lfiltic
from i1_arx import N, clean_output, noise, prbs_input
from i1_cv import MAX_ORDER, START, cv_mean_square
from i1_orders import fit_order, mean_square, random_input

def aic(u, y, n):
    """488개 식의 N ln V + 2d. 계수의 수 d는 2n이다"""
    return (N - START) * np.log(mean_square(fit_order(u, y, n, START), u, y, n, START)) + 4 * n

def simulate(theta, u, n):
    """입력만으로 계산한 출력. 시작 전에는 입력이 u[0]으로 유지되어 출력이 멈춰 있었다"""
    num, den = np.r_[0.0, theta[n:]], np.r_[1.0, theta[:n]]
    y0 = u[0] * num.sum() / den.sum()
    return lfilter(num, den, u, zi=lfiltic(num, den, y=[y0] * n, x=[u[0]] * n))[0]

if __name__ == "__main__":
    u, uv = prbs_input(), random_input(2, N)                 # 훈련 입력, 검증 입력
    y, yv = clean_output(u) + noise(5000, N), clean_output(uv) + noise(6000, N)
    orders = range(1, MAX_ORDER + 1)
    A = [aic(u, y, n) for n in orders]
    C = [np.sqrt(cv_mean_square(u, y, n, 5)) for n in orders]
    for name, n in (("AIC", np.argmin(A) + 1), ("교차검증", np.argmin(C) + 1)):
        theta = fit_order(u, y, n, START)                    # 488개 식을 모두 써서 다시 추정한다
        one_step = np.sqrt(mean_square(theta, uv, yv, n, START))
        sim = np.sqrt(np.mean((yv - simulate(theta, uv, n))[START:] ** 2))
        print(f"{name}: {n}차  AIC {A[n - 1]:.2f}  교차검증 오차 {C[n - 1]:.5f}"
              f"  검증 오차 {one_step:.5f}  시뮬레이션 오차 {sim:.5f}")
