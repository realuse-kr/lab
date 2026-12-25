"""M0-8 전체 계산. 무부하 VM-S·VM-L에 계단 전압을 걸 때 속도·전류의 해석해, 1차 근사, 수치 적분 확인.
등가 DC 모델: L di/dt = U - R i - k w, J dw/dt = k i (부하 토크 0, 마찰 0, 20 °C 값). 결과는 results.json."""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import m0_motor as mm
from timeconst_m008 import main, step_times

main()                                                    # 본문 코드의 출력
print()
P = mm.load()
U_STEP = 10.0                                             # 계단 전압(가정). 두 모터 모두 U/R이 순시 최대 전류 이하
LEVEL = 1 - math.exp(-1)                                  # 63.2 %
F = lambda x: float(x)


def exact(d, U, t):
    """해석해: 속도 w(t)[rad/s], 전류 i(t)[A]. 시정수 t1 > t2, t1 + t2 = tau_m, t1 * t2 = tau_e * tau_m"""
    te, tm = d["tau_e"], d["tau_m"]
    root = math.sqrt(tm * tm - 4 * te * tm)
    t1, t2 = (tm + root) / 2, (tm - root) / 2
    w = U / d["k"] * (1 - (t1 * np.exp(-t / t1) - t2 * np.exp(-t / t2)) / (t1 - t2))
    i = U / d["R"] * tm / (t1 - t2) * (np.exp(-t / t1) - np.exp(-t / t2))
    return w, i, t1, t2


def first_order(d, U, t):
    """1차 근사(L = 0): w = (U/k)(1 - e^(-t/tau_m)), i = (U/R) e^(-t/tau_m)"""
    e = np.exp(-t / d["tau_m"])
    return U / d["k"] * (1 - e), U / d["R"] * e


def numeric(d, U, t):
    """두 미분방정식을 그대로 수치 적분(Radau, 허용 상대 오차 1e-11)"""
    f = lambda _, x: [(U - d["R"] * x[0] - d["k"] * x[1]) / d["L"], d["k"] * x[0] / d["J"]]
    s = solve_ivp(f, (t[0], t[-1]), [0.0, 0.0], method="Radau", t_eval=t, rtol=1e-11, atol=[1e-9, 1e-9])
    return s.y[1], s.y[0]


R = {"U_step_V": U_STEP, "level_63": LEVEL, "grid_dt_s": 1e-6, "grid_end_s": 0.05}
t = np.arange(0, 50001) * 1e-6                            # 0~50 ms, 1 µs 간격
for name in ("VM-S", "VM-L"):
    d = mm.motor(P, name)
    w, i, t1, t2 = exact(d, U_STEP, t)
    w1, i1 = first_order(d, U_STEP, t)
    wn, inum = numeric(d, U_STEP, t)
    wf = U_STEP / d["k"]
    y, y1 = w / wf, w1 / wf
    te_, tm_, a1, a2, t63, t95, ip, imax = step_times(name, U_STEP)
    gap = y - y1
    cross = brentq(lambda s: float(np.interp(s, t, gap)), t[np.argmin(gap)], t[np.argmax(gap)])
    tp = math.log(t1 / t2) * t1 * t2 / (t1 - t2)
    w_max, i_max_umax, _, _ = exact(d, d["Umax"], np.array([tp]))
    t63_umax = step_times(name, d["Umax"])[4]
    m = R[name] = {
        "R": d["R"], "L": d["L"], "J": d["J"], "k": d["k"], "Umax": d["Umax"], "I_peak": d["I_peak"],
        "tau_e": d["tau_e"], "tau_m": d["tau_m"], "tm_over_te": d["tau_m"] / d["tau_e"], "te_over_tm": d["tau_e"] / d["tau_m"],
        "tau_1": t1, "tau_2": t2, "tau_1_plus_tau_2": t1 + t2, "tau_1_times_tau_2": t1 * t2, "te_times_tm": d["tau_e"] * d["tau_m"],
        "w_final": wf, "n_final_rpm": mm.rads_to_rpm(wf), "I_first_order_t0": U_STEP / d["R"],
        "t63_exact": t63, "t63_first": d["tau_m"], "t63_diff_s": t63 - d["tau_m"], "t63_diff_percent": 100 * (t63 / d["tau_m"] - 1),
        "t95_exact": t95, "t95_first": d["tau_m"] * math.log(20), "t95_diff_s": t95 - d["tau_m"] * math.log(20),
        "t95_diff_percent": 100 * (t95 / (d["tau_m"] * math.log(20)) - 1),
        "gap_min": F(gap.min()), "gap_min_t": F(t[np.argmin(gap)]), "gap_max": F(gap.max()), "gap_max_t": F(t[np.argmax(gap)]),
        "gap_cross_t": cross, "y_exact_at_tau_m": F(np.interp(d["tau_m"], t, y)),
        "error_area_exact_s": F(np.trapezoid(1 - y, t)), "error_area_first_s": F(np.trapezoid(1 - y1, t)),
        "i_peak": ip, "i_peak_t": tp, "i_peak_over_U_R": ip / (U_STEP / d["R"]), "i_peak_below_limit": bool(ip < d["I_peak"]),
        "Umax_i_peak": F(i_max_umax[0]), "Umax_I_first_order_t0": d["Umax"] / d["R"], "Umax_i_peak_over_limit": F(i_max_umax[0] / d["I_peak"]),
        "Umax_t63_exact": t63_umax, "Umax_t63_minus_10V_t63": t63_umax - t63,
        "U_for_peak_equal_limit": d["I_peak"] / (ip / U_STEP),
        "num_vs_exact_w_max_rel": F(np.max(np.abs(wn - w)) / wf), "num_vs_exact_i_max_rel": F(np.max(np.abs(inum - i)) / (U_STEP / d["R"])),
        "y_exact_end": F(y[-1]),
    }
    sel = slice(0, 15001, 50)                             # 그림용 0~15 ms, 0.05 ms 간격
    m["curve"] = {"t": t[sel].tolist(), "w_exact": w[sel].tolist(), "w_first": w1[sel].tolist(),
                  "i_exact": i[sel].tolist(), "i_first": i1[sel].tolist()}
    print(name, {a: (round(b, 9) if isinstance(b, float) else b) for a, b in m.items() if a != "curve"})

# 연습문제: VM-S의 L을 절반(15 µH)으로 바꾸면 63.2 % 시각은 기계 시정수보다 몇 % 늦은가
d = mm.motor(P, "VM-S"); d = dict(d, L=d["L"] / 2, tau_e=d["L"] / 2 / d["R"])
w, i, t1, t2 = exact(d, U_STEP, t)
t63 = brentq(lambda s: float(exact(d, U_STEP, np.array([s]))[0][0]) * d["k"] / U_STEP - LEVEL, 0.0, 0.02, xtol=1e-15)
R["exercise"] = {"L": d["L"], "tau_e": d["tau_e"], "tau_1": t1, "tau_2": t2, "t63_exact": t63,
                 "t63_diff_percent": 100 * (t63 / d["tau_m"] - 1), "i_peak": F(i.max())}
print("exercise", R["exercise"])

# 기준값(ref_m0.json의 같은 이름)과 같은 값인지 확인할 수 있도록 원래 값을 남긴다
R["ref_keys"] = {n: {k: mm.motor(P, n)[k] for k in ("k", "R", "L", "J", "tau_e", "tau_m", "Umax", "I_peak")} for n in ("VM-S", "VM-L")}
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
