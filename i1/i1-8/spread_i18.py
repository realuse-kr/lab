"""잡음만 새로 만든 데이터 500벌로 2차 ARX 모델의 계수를 500번 추정해 흩어짐을 본다. i1_arx.py를 쓴다."""
import numpy as np
from i1_arx import N, TRUE, Ts, clean_output, least_squares, noise, prbs_input

def estimate_many(scale=1.0, periods=1, sets=500, C=(1.0,)):
    """scale은 잡음의 배율, periods는 PRBS의 반복 횟수. 한 행이 데이터 한 벌의 a1, a2, b1, b2"""
    u = prbs_input(periods)
    clean = clean_output(u)
    return np.array([least_squares(u, clean + scale * noise(5000 + i, N * periods, C)) for i in range(sets)])

def physical(theta):
    """계수를 고유 진동수 [rad/s], 감쇠비, 정상상태 이득으로 바꾼다"""
    a1, a2, b1, b2 = theta
    s = np.log(np.roots([1, a1, a2]).astype(complex)[0]) / Ts
    return np.array([abs(s), -s.real / abs(s), (b1 + b2) / (1 + a1 + a2)])

if __name__ == "__main__":
    T = estimate_many()
    F = np.array([physical(t) for t in T])
    mean, std = T.mean(axis=0), T.std(axis=0, ddof=1)
    inside = np.mean(np.abs(T - mean) < 2 * std, axis=0)
    for i, name in enumerate(("a1", "a2", "b1", "b2")):
        print(f"{name}: 참 {TRUE[i]:.5f}, 평균 {mean[i]:.5f}, 표준편차 {std[i]:.5f}, ±2 표준편차 안 {inside[i]:.1%}")
    for i, name in enumerate(("고유 진동수", "감쇠비", "정상상태 이득")):
        print(f"{name}: 참 {physical(TRUE)[i]:.3f}, 표준편차 {F[:, i].std(ddof=1):.4f}")
    print(f"a1과 a2의 상관계수: {np.corrcoef(T[:, 0], T[:, 1])[0, 1]:.3f}")
