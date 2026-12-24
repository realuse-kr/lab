"""같은 훈련 데이터로 2차 ARX 모델과 2차 상태공간 모델을 만들고, 검증 데이터에서 출력 RMS를 비교한다."""
import numpy as np
from i1_arx import N, a, clean_output, least_squares, noise, prbs_input
from i1_models import simulate                       # ARX 계수와 입력만으로 출력 계산, 시작 전 정상 상태
from i1_orders import random_input
from i1_subspace import n4sid

def sim_ss(A, B, C, D, u):
    """x[k+1] = A x[k] + B u[k], y[k] = C x[k] + D u[k]. x[0]은 u[0]에 대한 정상 상태"""
    x, out = np.linalg.solve(np.eye(len(A)) - A, B[:, 0] * u[0]), []
    for uk in u:
        out.append((C @ x).item() + D.item() * uk)
        x = A @ x + B[:, 0] * uk
    return np.array(out)

def compare(seed, C=(1.0,)):
    """검증 RMS [측정 출력 기준, 잡음 없는 출력 기준]. C = (1.0,)은 ARX 가정 잡음, C = a는 백색 측정 잡음"""
    u, uv = prbs_input(), random_input(2, N)
    y = clean_output(u) + noise(seed, N, C)                      # 훈련 데이터
    yv0 = clean_output(uv)                                       # 검증 데이터의 잡음 없는 출력
    yv = yv0 + noise(seed + 1000, N, C)                          # 검증 데이터의 측정 출력
    _, A, B, Cm, D = n4sid(u, y)
    rms = lambda e: round(float(np.sqrt(np.mean(e ** 2))), 4)
    return {name: [rms(yv - ym), rms(yv0 - ym)] for name, ym in
            (("ARX", simulate(least_squares(u, y), uv)), ("상태공간", sim_ss(A, B, Cm, D, uv)))}

if __name__ == "__main__":
    for name, C in (("ARX 가정 잡음", (1.0,)), ("백색 측정 잡음", tuple(a))):
        print(name, compare(5000, C))
