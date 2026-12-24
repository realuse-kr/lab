"""피드백이 있을 때와 없을 때 입력 u와 측정 잡음 v의 같은 시각 상관계수를 비교한다. i1_arx.py, i1_closed.py를 쓴다."""
import numpy as np
from i1_arx import N, noise
from i1_closed import KP, closed_loop, reference

def one_set(seed, v=None, kp=KP):
    r = reference()                                     # 기준 신호 0.3 x PRBS
    v = noise(seed, N) if v is None else v              # 측정 잡음
    u, y = closed_loop(r, v, kp)                        # 피드백 있음: u[k] = kp(r[k] - y[k])
    u0, x0 = closed_loop(r, np.zeros(N), kp)            # 같은 r에 v = 0: 기준 신호가 만든 부분
    xv = (y - v) - x0                                   # 잡음 없는 출력 중 과거의 v가 만든 부분
    cov = lambda p: np.mean((p - p.mean()) * (v - v.mean()))
    s = u.std() * v.std()
    return {"open": np.corrcoef(r, v)[0, 1],            # 피드백 없음: 플랜트 입력은 r 그대로
            "closed": np.corrcoef(u, v)[0, 1],
            "share": (u - u0).std() / u.std(),          # 잡음이 만든 부분의 표준편차 / u의 표준편차
            "u_std": u.std(), "u0_std": u0.std(), "v_std": v.std(),
            "parts": [cov(u0) / s, -kp * cov(xv) / s, -kp * cov(v) / s]}

if __name__ == "__main__":
    d = one_set(5000)
    print(f"같은 시각 상관계수: 피드백 없음 {d['open']:.3f}, 피드백 있음 {d['closed']:.3f}")
    print(f"u의 표준편차 {d['u_std']:.3f}, v = 0일 때 {d['u0_std']:.3f}, 잡음이 만든 부분의 비 {d['share']:.3f}")
    print("피드백 있음의 상관계수 = 기준 신호 몫 {:.3f} + 과거 v 몫 {:.3f} + 같은 시각 v 몫 {:.3f}".format(*d["parts"]))
