import numpy as np
from i1_arx import TRUE, N, prbs_input, clean_output, noise

np.set_printoptions(suppress=True)
u = prbs_input()                                # 입력 508샘플
y_clean = clean_output(u)                       # 잡음 없는 출력
y = y_clean + noise(5000, N)                    # 측정 출력 (seed 5000)

def make_equations(u, y):                       # k = 2부터 한 줄에 식 하나
    Y = y[2:]                                   # y[k]
    P = np.column_stack([-y[1:-1], -y[:-2],     # -y[k-1], -y[k-2]
                         u[1:-1], u[:-2]])      # u[k-1], u[k-2]
    return P, Y

P, Y = make_equations(u, y)
print("P의 크기", P.shape)
for k in (28, 29, 30, 31):
    print(f"k={k}  Y {Y[k-2]:.3f}  P", P[k-2].round(3))
theta = np.linalg.lstsq(P, Y, rcond=None)[0]    # 잔차 제곱합이 가장 작은 계수
print("추정값", theta.round(4))
print("참값  ", TRUE.round(4))
normal = np.linalg.solve(P.T @ P, P.T @ Y)      # 정규방정식으로 푼 값
print("정규방정식과 차이가 1e-12보다 작음:", np.abs(normal - theta).max() < 1e-12)
r = Y - P @ theta                               # 잔차
print(f"잔차 제곱합 {r @ r:.4f}, 잔차의 표준편차 {np.sqrt(r @ r / (len(Y) - 4)):.4f}")
P0, Y0 = make_equations(u, y_clean)
clean = np.linalg.lstsq(P0, Y0, rcond=None)[0]
print("잡음 없는 데이터의 추정값", clean.round(4))
