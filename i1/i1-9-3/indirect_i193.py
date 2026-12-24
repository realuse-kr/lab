"""피드백이 걸린 데이터 한 벌로 플랜트 계수를 세 방법으로 구한다. i1_arx.py, i1_models.py, i1_closed.py를 쓴다."""
import numpy as np
from i1_arx import N, TRUE, least_squares, noise
from i1_models import estimate
from i1_closed import KP, closed_loop, reference

def gain(t):
    """정상상태 이득 (b1 + b2)/(1 + a1 + a2)"""
    return (t[2] + t[3]) / (1 + t[0] + t[1])

def indirect_from(r, y, kp):
    """r에서 y까지의 2차 OE 모델(f1, f2, c1, c2)을 구하고 a = f - c, b = c/kp로 되짚는다"""
    f1, f2, c1, c2 = estimate("OE", r, y)[0]
    return np.array([f1 - c1, f2 - c2, c1 / kp, c2 / kp])

if __name__ == "__main__":
    r = reference()                                      # 0.3 x PRBS, 508샘플
    u, y = closed_loop(r, noise(5000, N))                # u[k] = Kp(r[k] - y[k]), Kp = 1
    rows = {"직접 OE (u -> y)": estimate("OE", u, y)[0],
            "직접 ARX (u -> y)": least_squares(u, y),
            "간접 OE (r -> y)": indirect_from(r, y, KP)}
    print("방법               a1       a2       b1       b2      이득")
    for name, t in [("참값", TRUE)] + list(rows.items()):
        print(f"{name:<16}" + "".join(f"{x:9.5f}" for x in t) + f"{gain(t):9.4f}")