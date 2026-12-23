import numpy as np
from scipy.linalg import expm

H = 0.001
A = np.array([[-10.0, 0.0], [50.0, -50.0]])
B = np.array([[10.0], [0.0]])


def discretize():
    M = np.zeros((3, 3))
    M[:2, :2] = A
    M[:2, 2:] = B
    E = expm(M * H)
    return E[:2, :2], E[:2, 2]


def simulate(step=1.0, t_end=1.0):
    n = int(round(t_end / H))
    Ad, Bd = discretize()
    x = np.zeros(2)
    integ = 0.0
    u = 0.0
    pending = 0.0
    y_log = np.zeros(n + 1)
    u_log = np.zeros(n + 1)
    for k in range(n + 1):
        if k % 10 == 0:
            e = step - x[1]
            cand = integ + 20.0 * 0.01 * e
            raw = 2.0 * e + cand
            u = pending
            pending = min(1.8, max(-1.8, raw))
            if raw == pending or (raw - pending) * e < 0:
                integ = cand
        y_log[k] = x[1]
        u_log[k] = u
        d = -0.2 if k >= 500 else 0.0
        x = Ad @ x + Bd * (u + d)
    return np.arange(n + 1) * H, y_log, u_log


def metrics(t, y, step):
    m = t < 0.4999
    y = y[m]
    over = max(0.0, (y.max() - step) / step * 100.0)
    out = np.where(np.abs(y - step) > 0.02 * step)[0]
    k = out[-1] + 1 if len(out) else 0
    settle = t[k] if k < len(y) else float("nan")
    return {"overshoot_pct": over, "settling_s": settle}


if __name__ == "__main__":
    for s in (0.5, 1.0, 1.5):
        t, y, u = simulate(s)
        r = metrics(t, y, s)
        print(f"step {s}: overshoot {r['overshoot_pct']:.3f} %, settling {r['settling_s']:.3f} s, "
              f"y(0.6 s) {y[600]:.5f}, y(1.0 s) {y[1000]:.5f}")
