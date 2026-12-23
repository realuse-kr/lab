import importlib
import numpy as np
from scipy.integrate import solve_ivp
from reference import sim, met                      # 실행 전에 만든 기준 계산

def replay(t, u):                                   # 기록된 u와 외란을 넣어 플랜트를 따로 적분
    x, y = np.zeros(2), [0.0]
    for k in range(len(t) - 1):
        v = u[k] + (-0.2 if k >= 500 else 0.0)
        f = lambda _, s: [10 * (v - s[0]), 50 * (s[0] - s[1])]
        x = solve_ivp(f, (0, 1e-3), x, rtol=1e-10, atol=1e-12).y[:, -1]
        y.append(x[1])
    return np.array(y)

cases = [(r, d) for r in ("forward", "tustin", "backward") for d in (0, 1)]
print("기준 계산, step 0.5")
for r, d in cases:
    t, y, _ = sim(0.5, 1.0, r, d)
    print(f"  {r:8s} 지연 {d}주기: 오버슈트 {met(t, y, 0.5)[0]:5.2f} %")
for i in (1, 2, 3):
    servo = importlib.import_module(f"servo_run{i}")
    t, r, y, u = servo.simulate(0.5)
    m = servo.metrics(t, y, 0.5)
    hold = np.ptp(u[:1000].reshape(-1, 10), axis=1).max()
    gap = {c: abs(y - sim(0.5, 1.0, *c)[1]).max() for c in cases}
    rule, d = min(gap, key=gap.get)
    print(f"실행 {i}: 오버슈트 {m['overshoot_pct']:.2f} %, 정착 {m['settling_s']:.3f} s")
    print(f"  플랜트 재계산 차이 1e-8 미만 {abs(y - replay(t, u)).max() < 1e-8}, 10 ms 유지 {hold == 0}")
    print(f"  일치한 기준 계산: {rule}, 지연 {d}주기 (차이 1e-12 미만 {gap[rule, d] < 1e-12})")
