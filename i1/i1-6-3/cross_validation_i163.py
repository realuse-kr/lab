"""훈련 데이터 한 벌에서 5겹 교차검증으로 ARX 차수를 고른다. i1_arx.py, i1_orders.py, i1_cv.py를 쓴다."""
import numpy as np
from i1_arx import N, clean_output, noise, prbs_input
from i1_cv import MAX_ORDER, START, fold_index
from i1_orders import fit_order, rows

def cv_rms(u, y, n, K=5):
    P, Y = rows(u, y, n, START)                 # n차 모델의 식 488개
    error = np.zeros(len(Y))
    for hold in fold_index(len(Y), K):          # hold: 이번에 뺀 묶음의 번호
        keep = np.setdiff1d(np.arange(len(Y)), hold)
        theta = np.linalg.lstsq(P[keep], Y[keep], rcond=None)[0]
        error[hold] = Y[hold] - P[hold] @ theta
    return np.sqrt(np.mean(error ** 2))

if __name__ == "__main__":
    u = prbs_input()
    y = clean_output(u) + noise(5000, N)
    order = np.arange(1, MAX_ORDER + 1)
    rms = np.array([cv_rms(u, y, n) for n in order])
    for n in range(1, 7):
        print(f"{n}차: 교차검증 오차(RMS) {rms[n - 1]:.6f}")
    print("오차가 가장 작은 차수", order[rms.argmin()])
    best = order[rms <= 1.01 * rms.min()][0]    # 최솟값의 1% 안에서 가장 작은 차수
    print("1% 기준으로 고른 차수", best)
    print("전체 식으로 다시 구한 계수", fit_order(u, y, best, START).round(4))
