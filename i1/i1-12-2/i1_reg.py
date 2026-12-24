"""I1-12 묶음 공통: 길이 M의 FIR 모델, 최소제곱과 정규화 최소제곱. i1_arx.py를 쓴다."""
import numpy as np
from scipy.signal import lfilter
from i1_arx import a, b

M = 100                                         # FIR 계수의 수(임펄스 응답 5초)
LAMBDAS = np.logspace(-3, 3, 31)                # 벌점 세기 후보
ALPHAS = (0.8, 0.85, 0.9, 0.95)                 # TC 벌점의 감쇠율 후보


def true_impulse():
    """플랜트 임펄스 응답 g[1] ~ g[M]"""
    return lfilter(b, a, np.r_[1.0, np.zeros(M)])[1:]


def fir_matrix(u):
    """행 k = 0 ~ len(u) - 1, 열 i = 1 ~ M에 u[k - i]. k - i < 0이면 시작 전에 유지된 u[0]을 넣는다"""
    up = np.r_[np.full(M, u[0]), u]
    return np.column_stack([up[M - i:M - i + len(u)] for i in range(1, M + 1)])


def ridge_penalty():
    return np.eye(M)


def tc_penalty(alpha):
    """TC 벌점 행렬: 사전 공분산 P[k, l] = alpha^max(k, l)의 역행렬"""
    k = np.arange(1, M + 1)
    return np.linalg.inv(np.minimum.outer(alpha ** k, alpha ** k))


def regularized(Phi, y, penalties):
    """(이름, 벌점 행렬) 후보와 LAMBDAS 가운데 일반화 교차검증(GCV) 값이 가장 작은 조합으로 푼다.
    GCV = n × 잔차 제곱합 ÷ (n - tr(H))², H는 y에서 예측값으로 가는 행렬"""
    best = None
    for name, K in penalties:
        for lam in LAMBDAS:
            A = Phi.T @ Phi + lam * K
            th = np.linalg.solve(A, Phi.T @ y)
            r = y - Phi @ th
            tr = np.trace(Phi @ np.linalg.solve(A, Phi.T))
            g = len(y) * (r @ r) / (len(y) - tr) ** 2
            if best is None or g < best[0]:
                best = (g, th, float(lam), name)
    return best[1], best[2], best[3]
