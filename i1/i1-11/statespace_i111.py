"""상태 방정식과 전달함수로 단위 계단 응답을 계산하고, 상태 좌표를 바꾼 모델과 비교한다."""
import numpy as np
from scipy.signal import lfilter
from i1_arx import a, b
from i1_subspace import plant_ss


def simulate(A, B, C, D, u):
    """x[0] = 0에서 x[k+1] = A x[k] + B u[k], y[k] = C x[k] + D u[k]"""
    x, ys, X = np.zeros(A.shape[0]), [], []
    for uk in u:
        ys.append((C @ x).item() + D.item() * uk)
        X.append(x.copy())
        x = A @ x + B[:, 0] * uk
    return np.array(ys), np.array(X)


if __name__ == "__main__":
    A, B, C, D = plant_ss()                            # x1 = 출력, x2 = 출력의 시간 미분
    u = np.ones(100)                                   # k = 0부터 1, 그 전에는 0
    y_ss, X = simulate(A, B, C, D, u)
    y_tf = lfilter(b, a, u)                            # 전달함수, 시작 전 값은 0
    T = np.array([[1.0, 0.5], [0.0, 2.0]])             # 새 상태 = T × 원래 상태
    Ti = np.linalg.inv(T)
    y_T, XT = simulate(T @ A @ Ti, T @ B, C @ Ti, D, u)
    print("A =", np.round(A, 5).tolist(), " B =", np.round(B[:, 0], 5).tolist())
    print("크기: A의 고윳값", np.abs(np.linalg.eigvals(A)).round(5), " 전달함수 극점", np.abs(np.roots(a)).round(5))
    print(f"출력 최대 차: 상태공간 {np.abs(y_ss - y_tf).max():.1e}, 좌표를 바꾼 모델 {np.abs(y_T - y_tf).max():.1e}")
    f6 = lambda v: " ".join(f"{e:.6f}" for e in v)
    print(f"k = 99의 상태: 원래 [{f6(X[-1])}], 좌표를 바꾼 모델 [{f6(XT[-1])}]")
