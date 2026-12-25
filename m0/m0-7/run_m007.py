"""M0-7 전체 계산. 회전자를 멈춘(역기전력 0) VM-S, VM-L에 계단 전압을 걸 때의 전류.
등가 DC 모델 U = R*i + L*di/dt. 해석해, Forward Euler(고정 시간 스텝), ZOH 이산화 식, solve_ivp(RK45)를 비교한다.
가정: 인버터는 이상적인 전압원, R은 20 °C 값, L은 전류와 상관없이 일정, 마찰 0. 결과는 results.json."""
import json
import math
import numpy as np
from scipy.integrate import solve_ivp
import m0_motor as mm
import current_step_m007 as cs

cs.main()
P = mm.load()
U, H, T_END = cs.U, cs.H, cs.T_END
R_OUT = {"assumptions": "회전자 고정(역기전력 0), 등가 DC 모델 U = R*i + L*di/dt, 이상적인 전압원, R 20 °C, L 일정",
         "U_V": U, "h_s": H, "t_end_s": T_END, "motors": {}}


def zoh(R, L, h, n):
    """ZOH 이산화 식 i[k+1] = a*i[k] + (1 - a)*U/R, a = e^(-h/tau_e)"""
    a = math.exp(-h * R / L)
    i = np.zeros(n)
    for k in range(n - 1):
        i[k + 1] = a * i[k] + (1.0 - a) * U / R
    return i


for name in ("VM-S", "VM-L"):
    m = mm.motor(P, name)
    R, L, tau = m["R"], m["L"], m["tau_e"]
    I_f = U / R
    t, exact, euler = cs.step_current(R, L)
    err_e = euler - exact
    k_max = int(np.argmax(np.abs(err_e)))
    k_tau = int(round(tau / H))
    ivp = solve_ivp(lambda _t, i: (U - R * i) / L, (0.0, T_END), [0.0], method="RK45", t_eval=t, rtol=1e-10, atol=1e-10)
    err_ivp = ivp.y[0] - exact
    err_zoh = zoh(R, L, H, len(t)) - exact
    t_cross95 = t[int(np.argmax(exact >= 0.95 * I_f))]           # 격자에서 95 %를 처음 넘는 시각(확인용)
    ratios = [1, 2, 3, 5]
    d = {"R_ohm": R, "L_H": L, "tau_e_s": tau, "I_final_A": I_f, "slope0_A_per_s": U / L,
         "table": [{"t_over_tau": r, "t_s": r * tau, "i_A": I_f * (1 - math.exp(-r)), "percent": 100 * (1 - math.exp(-r))} for r in ratios],
         "t_632_s": tau * math.log(1 / (1 - 0.632)), "t_95_s": tau * math.log(20), "t_99_s": tau * math.log(100),
         "t_95_over_tau": math.log(20), "t_cross95_grid_s": float(t_cross95),
         "linear_time_to_final_s": I_f / (U / L),
         "euler_max_abs_A": float(np.max(np.abs(err_e))), "euler_max_percent_of_final": float(100 * np.max(np.abs(err_e)) / I_f),
         "euler_max_at_s": float(t[k_max]), "euler_at_tau_A": float(euler[k_tau]), "exact_at_tau_A": float(exact[k_tau]),
         "euler_minus_exact_at_tau_A": float(err_e[k_tau]), "euler_always_above": bool(np.all(err_e[1:] > 0)),
         "zoh_max_abs_A": float(np.max(np.abs(err_zoh))), "ivp_max_abs_A": float(np.max(np.abs(err_ivp))), "ivp_nfev": int(ivp.nfev),
         "Umax_V": m["Umax"], "Umax_final_A": m["Umax"] / R, "I_peak_A": m["I_peak"],
         "Umax_time_to_I_peak_s": -tau * math.log(1 - m["I_peak"] / (m["Umax"] / R)),
         "Umax_slope0_A_per_s": m["Umax"] / L}
    hot = mm.continuous_current(P, name)["R_hot"]                    # 권선 155 °C의 R(구리 온도계수 가정)
    d["hot_155C"] = {"R_ohm": hot, "tau_e_s": L / hot, "I_final_A": U / hot}
    R_OUT["motors"][name] = d

# 연습문제: VM-S에서 시간 스텝 크기를 50 µs와 5 µs로 바꾼 Forward Euler
m = mm.motor(P, "VM-S")
ex = {}
for h in (50e-6, 5e-6):
    cs.H = h
    t, exact, euler = cs.step_current(m["R"], m["L"])
    ex[f"{h * 1e6:.0f}us"] = {"h_s": h, "euler_max_abs_A": float(np.max(np.abs(euler - exact))), "euler_at_tau_A": float(euler[int(round(m["tau_e"] / h))])}
cs.H = H
R_OUT["exercise"] = ex

# 그림용 곡선: 0~4 ms, 10 µs 간격
curve = {"t_s": [round(k * H, 9) for k in range(401)]}
for name in ("VM-S", "VM-L"):
    d = R_OUT["motors"][name]
    t, exact, euler = cs.step_current(d["R_ohm"], d["L_H"])
    curve[name] = {"exact_A": exact[:401].tolist(), "euler_minus_exact_A": (euler - exact)[:401].tolist(),
                   "zoh_minus_exact_A": (zoh(d["R_ohm"], d["L_H"], H, len(t)) - exact)[:401].tolist()}
R_OUT["curve"] = curve

for name, d in R_OUT["motors"].items():
    print(name, {k: (round(v, 9) if isinstance(v, float) else v) for k, v in d.items() if k != "table"})
    for row in d["table"]:
        print("  ", {k: round(v, 6) for k, v in row.items()})
print("exercise", ex)
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R_OUT, f, ensure_ascii=False, indent=1)
