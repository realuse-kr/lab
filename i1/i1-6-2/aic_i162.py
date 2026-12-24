"""훈련 데이터 한 벌에서 ARX 차수 1~20의 AIC를 계산한다. i1_arx.py와 i1_orders.py를 쓴다."""
import numpy as np
from i1_arx import N as total, clean_output, noise, prbs_input
from i1_orders import fit_order, mean_square

START, MAX_ORDER = 20, 20                       # 모든 차수에서 k = 20부터의 샘플을 쓴다
N = total - START                               # 488

def training_error(u, y):
    """차수마다 계수를 추정하고, 같은 데이터의 1스텝 앞 예측 오차를 제곱 평균한다"""
    return np.array([mean_square(fit_order(u, y, n, START), u, y, n, START)
                     for n in range(1, MAX_ORDER + 1)])

if __name__ == "__main__":
    u = prbs_input()
    y = clean_output(u) + noise(5000, total)
    V = training_error(u, y)
    order = np.arange(1, MAX_ORDER + 1)
    d = 2 * order                               # 계수의 수
    fit, penalty = N * np.log(V), 2 * d         # np.log는 자연로그 ln
    aic = fit + penalty
    for n in range(1, 7):
        i = n - 1
        print(f"{n}차: RMS {np.sqrt(V[i]):.5f}  N ln V {fit[i]:9.2f}"
              f"  벌점 {penalty[i]:2d}  AIC {aic[i]:9.2f}")
    print("훈련 오차가 가장 작은 차수", order[V.argmin()])
    print("AIC가 가장 작은 차수", order[aic.argmin()])
