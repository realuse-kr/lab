"""데이터 128샘플로 FIR 계수 100개를 최소제곱과 리지 정규화로 구한다. i1_reg.py의 GCV로 벌점 세기를 고른다."""
import numpy as np
from i1_arx import clean_output, noise
from i1_orders import random_input
from i1_reg import LAMBDAS, M, fir_matrix, regularized, ridge_penalty, true_impulse

def gcv_curve(Phi, y):
    """후보 λ마다 GCV = n × 잔차 제곱합 ÷ (n − tr(H))² (i1_reg.regularized와 같은 식)"""
    out = []
    for lam in LAMBDAS:
        A = Phi.T @ Phi + lam * np.eye(M)
        r = y - Phi @ np.linalg.solve(A, Phi.T @ y)
        tr = np.trace(Phi @ np.linalg.solve(A, Phi.T))
        out.append(len(y) * (r @ r) / (len(y) - tr) ** 2)
    return np.array(out)

if __name__ == "__main__":
    g = true_impulse()                                   # 참 임펄스 응답 g[1] ~ g[100]
    u = random_input(1, 128)
    Phi = fir_matrix(u)                                  # 128행 100열, 시작 전 입력은 u[0]
    y = clean_output(u) + noise(5000, 128)
    ls = np.linalg.lstsq(Phi, y, rcond=None)[0]
    ridge, lam, _ = regularized(Phi, y, [("ridge", ridge_penalty())])
    rms = lambda th: np.sqrt(np.mean((th - g) ** 2))
    print(f"식 {Phi.shape[0]}개, 계수 {Phi.shape[1]}개, GCV가 고른 λ = {lam:.4g}")
    print(f"참 임펄스 응답: 합 {g.sum():.4f}, 최댓값 {g.max():.4f}")
    for name, th in (("최소제곱", ls), ("리지", ridge)):
        print(f"{name}: 임펄스 응답 RMS 오차 {rms(th):.4f}, 합 {th.sum():.4f}, 최댓값 {th.max():.4f}")
