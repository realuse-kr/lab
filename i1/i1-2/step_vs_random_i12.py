import numpy as np
from i1_inputs import N, a, b, step_input, random_input, clean_output, noise

def estimate_once(u, seed):                        # 잡음을 한 번 뽑아 계수 4개를 추정한다
    y = clean_output(u) + noise(seed)              # 측정 출력
    X = np.column_stack([-y[1:N-1], -y[0:N-2], u[1:N-1], u[0:N-2]])    # k = 2~507
    return np.linalg.lstsq(X, y[2:], rcond=None)[0]

print(f"{'참값':12s} a1 {a[1]:.4f}  a2 {a[2]:.4f}  b1 {b[1]:.4f}  b2 {b[2]:.4f}")
for name, u in (("계단 입력", step_input()), ("무작위 입력", random_input())):
    T = np.array([estimate_once(u, 5000 + i) for i in range(500)])     # 잡음만 바꿔 500회
    m, s = T.mean(axis=0), T.std(axis=0, ddof=1)
    total, diff = T[:, 2] + T[:, 3], T[:, 2] - T[:, 3]
    gain = total / (1 + T[:, 0] + T[:, 1])                             # 정상 상태 이득
    changes = np.sum(u[1:N-1] != u[0:N-2])         # u[k-1]과 u[k-2]가 다른 식의 수
    print(f"[{name}] u[k-1]과 u[k-2]가 다른 식 {changes}개 / {N - 2}개")
    print("  평균     " + "  ".join(f"{v:.4f}" for v in m))
    print("  표준편차 " + "  ".join(f"{v:.4f}" for v in s))
    print(f"  b1+b2의 표준편차 {total.std(ddof=1):.4f}, b1-b2의 표준편차 {diff.std(ddof=1):.4f}")
    print(f"  정상 상태 이득의 표준편차 {gain.std(ddof=1):.4f}")
