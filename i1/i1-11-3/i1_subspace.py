"""I1-11 묶음 공통: 상태공간 모델과 부분공간 식별(N4SID 방식의 기본 계산). i1_arx.py를 쓴다."""
import numpy as np
from scipy.signal import cont2discrete
from i1_arx import Ts, wn, zeta

I_ROWS = 10                                     # 블록 행의 수 i (과거와 미래 각각)


def plant_ss():
    """x1 = 출력, x2 = 출력의 시간 미분인 연속 시간 상태공간을 ZOH로 이산화한다"""
    Ac = np.array([[0.0, 1.0], [-wn**2, -2 * zeta * wn]])
    Bc = np.array([[0.0], [wn**2]])
    Cc = np.array([[1.0, 0.0]])
    Ad, Bd, Cd, Dd, _ = cont2discrete((Ac, Bc, Cc, np.zeros((1, 1))), Ts, "zoh")
    return Ad, Bd, Cd, Dd


def hankel(x, start, rows, cols):
    """행 r, 열 c에 x[start + r + c]를 넣는 블록 행렬"""
    return np.array([x[start + r:start + r + cols] for r in range(rows)])


def oblique(Yf, Uf, Wp):
    """Yf를 Uf 방향을 따라 Wp의 행공간에 비스듬히 투영한다"""
    Pi = np.eye(Uf.shape[1]) - np.linalg.pinv(Uf) @ Uf      # Uf의 행공간에 직교하는 투영
    return (Yf @ Pi) @ np.linalg.pinv(Wp @ Pi) @ Wp


def n4sid(u, y, n=2, i=I_ROWS):
    """특잇값, 추정한 A, B, C, D. 계산 순서: 블록 행렬 → 비스듬한 투영 → 특잇값 분해 → 상태열 → 최소제곱"""
    j = len(y) - 2 * i + 1
    U, Y = hankel(u, 0, 2 * i, j), hankel(y, 0, 2 * i, j)
    Wp, Wp1 = np.vstack([U[:i], Y[:i]]), np.vstack([U[:i + 1], Y[:i + 1]])
    O = oblique(Y[i:], U[i:], Wp)
    O1 = oblique(Y[i + 1:], U[i + 1:], Wp1)
    W, s, _ = np.linalg.svd(O, full_matrices=False)
    G = W[:, :n] * np.sqrt(s[:n])                   # 확장 관측 행렬
    X = np.linalg.pinv(G) @ O                       # 상태열 x[i] ~ x[i + j - 1]
    X1 = np.linalg.pinv(G[:-1]) @ O1                # 상태열 x[i + 1] ~ x[i + j]
    L = np.vstack([X1, Y[i:i + 1]])
    R = np.vstack([X, U[i:i + 1]])
    T = L @ np.linalg.pinv(R)
    return s, T[:n, :n], T[:n, n:], T[n:, :n], T[n:, n:]
