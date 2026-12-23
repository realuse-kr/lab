"""I1 시리즈 공통 가상 데이터. 같은 seed로 실행하면 i1_data.csv와 같은 파일이 나온다."""
import csv, json
import numpy as np
from scipy.signal import cont2discrete, lfilter

p = json.load(open("i1_params.json", encoding="utf-8"))
wn, zeta, Ts, N = p["wn_rad_s"], p["zeta"], p["Ts_s"], p["N"]
b, a, _ = cont2discrete(([wn**2], [1, 2 * zeta * wn, wn**2]), Ts, "zoh")
b = b.ravel()
rng = np.random.default_rng(p["seed"])
u = np.repeat(rng.choice([-1.0, 1.0], N // p["input_hold_samples"] + 1), p["input_hold_samples"])[:N]
e = rng.normal(0, p["noise_e_std"], N)
y0 = lfilter(b, a, u)                                  # 잡음 없는 출력
v = lfilter([1.0], [1.0, -p["noise_ar1"]], e)          # 색잡음 v[k] = 0.8 v[k-1] + e[k]
with open("i1_data.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["k", "t_s", "u", "y", "y_noise_free"])
    for k in range(N):
        w.writerow([k, f"{k * Ts:.2f}", f"{u[k]:.0f}", f"{y0[k] + v[k]:.6f}", f"{y0[k]:.6f}"])
print("a =", np.round(a, 6), " b =", np.round(b, 6))
print("잡음 v의 표준편차 = %.4f, 잡음 없는 출력의 표준편차 = %.4f" % (v.std(), y0.std()))
