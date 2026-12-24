"""같은 기준 신호와 같은 측정 잡음으로, 피드백이 있을 때와 없을 때 ARX와 OE 계수를 추정한다. i1_arx.py, i1_models.py, i1_closed.py를 쓴다."""
from i1_arx import N, TRUE, clean_output, noise, prbs_input
from i1_models import estimate
from i1_closed import KP, closed_loop

def one_set(seed, r_amp=0.3, kp=KP):
    r = r_amp * prbs_input()                            # 기준 신호
    v = noise(seed, N)                                  # 측정 잡음, A(q)v = e
    data = {"피드백 없음": (r, clean_output(r) + v),     # 플랜트 입력이 r 그대로
            "피드백 있음": closed_loop(r, v, kp)}        # u[k] = kp(r[k] - y[k])
    return {(kind, cond): estimate(kind, u, y)[0]       # 측정한 u와 y만 쓴다
            for cond, (u, y) in data.items() for kind in ("ARX", "OE")}

def gain(t):
    """정상상태 이득 (b1 + b2) / (1 + 분모 계수 두 개의 합)"""
    return (t[2] + t[3]) / (1 + t[0] + t[1])

def report(seed=5000, r_amp=0.3):
    fmt = lambda t: "  ".join(f"{x:.5f}" for x in t)     # 순서: 분모 계수 두 개, b1, b2
    print(f"참 계수: {fmt(TRUE)}  정상상태 이득 1")
    for (kind, cond), t in sorted(one_set(seed, r_amp).items()):
        print(f"{kind} {cond}: {fmt(t)}  정상상태 이득 {gain(t):.3f}")

if __name__ == "__main__":
    report()
