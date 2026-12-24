"""데이터 500벌로 2차 ARX 모델의 95% 오차 막대를 실제 흩어짐과 비교한다. i1_arx.py를 쓴다."""
import numpy as np
from i1_arx import TRUE, a, clean_output, noise, prbs_input, regressors

NOISES = {"ARX 가정": (1.0,), "ARMAX": (1.0, -0.8), "백색 측정 잡음": tuple(a)}   # A(q)v = C(q)e의 C

def one_set(u, y):
    """계수, 표준오차, 잔차의 자기상관 판정에 걸렸는지"""
    P, Y = regressors(u, y)                              # k = 2부터의 식, 열 순서 a1, a2, b1, b2
    theta = np.linalg.lstsq(P, Y, rcond=None)[0]
    eps = Y - P @ theta                                  # 잔차
    se = np.sqrt(np.diag(eps @ eps / (len(Y) - 4) * np.linalg.inv(P.T @ P)))
    r = np.array([eps[m:] @ eps[:-m] for m in range(1, 26)]) / (eps @ eps)
    lim = 1.96 / np.sqrt(len(Y))
    return theta, se, bool(np.sum(np.abs(r) > lim) >= 4 or np.abs(r).max() > 2 * lim)

def monte_carlo(C, periods=1, seeds=range(5000, 5500)):
    u = prbs_input(periods); clean = clean_output(u)
    out = [one_set(u, clean + noise(sd, len(u), C)) for sd in seeds]
    return (np.array([o[i] for o in out]) for i in range(3))   # 계수, 표준오차, 판정에 걸렸는지

if __name__ == "__main__":
    for name, C in NOISES.items():
        T, S, F = monte_carlo(C)
        print(f"[{name}] 자기상관 판정에 걸린 벌 {F.sum()}/500")
        for i, n in enumerate(("a1", "a2", "b1", "b2")):
            t, s, std = T[:, i], S[:, i], T[:, i].std(ddof=1)
            hit, hit_mean = np.sum(abs(t - TRUE[i]) < 1.96 * s), np.sum(abs(t - t.mean()) < 1.96 * s)
            print(f"  {n}: 표준오차 평균 {s.mean():.5f}  실제 표준편차 {std:.5f}  비 {s.mean() / std:.2f}  "
                  f"참 계수 포함 {hit}  평균 포함 {hit_mean}  치우침 {t.mean() - TRUE[i]:+.5f}")
