"""M0-20 전체 계산. 연속 토크(정상상태 열)와 순시 토크를 낼 수 있는 시간, 해석해 대조, 그림 데이터."""
import json, math, runpy
import numpy as np
from scipy.integrate import solve_ivp
import m0_motor as mm
from thermal_m020 import P, heating, time_to_limit

runpy.run_path("thermal_m020.py", run_name="__main__")   # 본문 코드의 출력
print()
ALPHA = P["copper"]["alpha_R_per_K"]
R = {"note": "모든 값은 가정한 가상 모터 VM-S, VM-L의 1차 열 모델 계산이다. 시험값이 아니다."}


def analytic(m, I, R_fixed=None):
    """같은 식의 해석해. dθ/dt = (c0 + c1·θ)/C_th 꼴의 1차 선형 미분방정식이다.
    155 °C에 닿는 시각과 평형 온도(c1 < 0일 때만 정상상태가 있다)를 돌려준다"""
    Rth, C, Ta, Tm = m["Rth_KperW"], m["tau_th_s"] / m["Rth_KperW"], m["T_amb_C"], m["T_wmax_C"]
    if R_fixed is None:
        c1 = I**2 * m["R20_ohm"] * ALPHA - 1.0 / Rth
        c0 = I**2 * m["R20_ohm"] * (1.0 - ALPHA * P["copper"]["T_ref_C"]) + Ta / Rth
    else:
        c1, c0 = -1.0 / Rth, I**2 * R_fixed + Ta / Rth
    th_eq = -c0 / c1
    if c1 < 0 and th_eq <= Tm:
        return math.inf, th_eq
    return C / c1 * math.log((Tm - th_eq) / (Ta - th_eq)), (th_eq if c1 < 0 else None)


def fin(x):
    return None if math.isinf(x) else float(x)


for name, key in (("VM-S", "S"), ("VM-L", "L")):
    m = P["motors"][name]
    k20, k100 = mm.motor(P, name, 20.0)["k"], mm.motor(P, name, 100.0)["k"]
    cc = mm.continuous_current(P, name)
    T_stall = mm.target_motor_point(P, key)["T_stall"]
    R20, R155 = m["R20_ohm"], mm.R_at(m["R20_ohm"], P, m["T_wmax_C"])
    d = {"k_20C": k20, "k_100C": k100, "C_th_JperK": m["tau_th_s"] / m["Rth_KperW"],
         "R20": R20, "R_155C": R155, "R_40C": mm.R_at(R20, P, 40.0),
         "cont_I": cc["I_cont"], "cont_P_loss": cc["P_loss"], "cont_R_hot": cc["R_hot"],
         "cont_T_20C": k20 * cc["I_cont"], "cont_T_100C": k100 * cc["I_cont"], "T_stall": T_stall,
         "I_peak": m["I_peak_A"], "T_peak_20C": k20 * m["I_peak_A"], "T_peak_100C": k100 * m["I_peak_A"],
         "cont_T_100C_minus_T_stall": k100 * cc["I_cont"] - T_stall, "k_ratio_100C_over_20C": k100 / k20,
         "cont_T_20C_over_100C": k20 / k100, "cases": {}}
    for case, I in (("peak", m["I_peak_A"]), ("stall_20C", T_stall / k20), ("stall_100C", T_stall / k100)):
        t_num, t_R20, t_R155 = time_to_limit(name, I), time_to_limit(name, I, R20), time_to_limit(name, I, R155)
        t_an, th_eq = analytic(m, I)
        t_an20, th_eq20 = analytic(m, I, R20)
        e = {"I": I, "I_over_cont": I / cc["I_cont"], "T_20C": k20 * I, "T_100C": k100 * I,
             "t_to_155": fin(t_num), "t_to_155_analytic": fin(t_an),
             "abs_diff_s": (abs(t_num - t_an) if math.isfinite(t_an) else (0.0 if math.isinf(t_num) else None)),
             "t_over_tau_th": fin(t_num / m["tau_th_s"]), "steady_winding_C": th_eq,
             "loss_at_40C_W": I**2 * mm.R_at(R20, P, 40.0), "loss_at_155C_W": I**2 * R155,
             "heat_out_at_155C_W": (m["T_wmax_C"] - m["T_amb_C"]) / m["Rth_KperW"],
             "runaway_ratio_I2R20aRth": I**2 * R20 * ALPHA * m["Rth_KperW"],
             "t_to_155_R20_fixed": fin(t_R20), "t_to_155_R20_fixed_analytic": fin(t_an20),
             "steady_winding_C_R20_fixed": th_eq20, "t_to_155_R155_fixed": fin(t_R155),
             "ratio_R20_fixed_over_corrected": (t_R20 / t_num if math.isfinite(t_R20) and math.isfinite(t_num) else None),
             "ratio_R155_fixed_over_corrected": (t_R155 / t_num if math.isfinite(t_R155) and math.isfinite(t_num) else None),
             "minutes_to_155": fin(t_num / 60.0), "rise_rate_at_40C_Kps": (I**2 * mm.R_at(R20, P, 40.0)) / (m["tau_th_s"] / m["Rth_KperW"]),
             "dloss_dtheta_WperK": I**2 * R20 * ALPHA, "loss_40C_over_heat_out_155C": I**2 * mm.R_at(R20, P, 40.0) * m["Rth_KperW"] / (m["T_wmax_C"] - m["T_amb_C"]), "dheatout_dtheta_WperK": 1.0 / m["Rth_KperW"]}
        d["cases"][case] = e
    # 그림 v1: 토크별로 155 °C까지의 시간(연속 전류의 1.01배부터 순시 최대 전류까지)
    Ig = np.geomspace(1.01 * cc["I_cont"], m["I_peak_A"], 60)
    tg = np.array([time_to_limit(name, I, t_end=1.0e6) for I in Ig])
    ta = np.array([analytic(m, I)[0] for I in Ig])
    d["curve"] = {"I": Ig.tolist(), "t": tg.tolist(), "T_20C": (k20 * Ig).tolist(), "T_100C": (k100 * Ig).tolist(),
                  "max_rel_diff_vs_analytic": float(np.max(np.abs(tg - ta) / ta))}
    R[name] = d

# 그림 v2: VM-S 권선 온도의 시간 변화
m = P["motors"]["VM-S"]
S = R["VM-S"]["cases"]
trace = {}
for lab, I, R_fixed, t_end in (("peak", S["peak"]["I"], None, 200.0), ("peak_R20", S["peak"]["I"], m["R20_ohm"], 200.0),
                               ("stall_100C", S["stall_100C"]["I"], None, 3000.0), ("stall_100C_R20", S["stall_100C"]["I"], m["R20_ohm"], 3000.0),
                               ("stall_20C", S["stall_20C"]["I"], None, 3000.0)):
    tt = np.linspace(0.0, t_end, 301)
    s = solve_ivp(heating, (0.0, t_end), [m["T_amb_C"]], args=(I, m, R_fixed), t_eval=tt, rtol=1e-10, atol=1e-10)
    trace[lab] = {"t": s.t.tolist(), "theta": s.y[0].tolist()}
R["VM-S_trace"] = trace

# 연습문제: VM-S의 열저항을 0.15 K/W로 바꾸고(열 시정수 600 s는 그대로) 다시 계산한다
import copy, thermal_m020
P2 = copy.deepcopy(P); P2["motors"]["VM-S"]["Rth_KperW"] = 0.15
thermal_m020.P = P2
c2 = mm.continuous_current(P2, "VM-S")
R["exercise"] = {"Rth_KperW": 0.15, "cont_I": c2["I_cont"], "cont_T_20C": R["VM-S"]["k_20C"] * c2["I_cont"],
                 "cont_T_100C": R["VM-S"]["k_100C"] * c2["I_cont"], "t_peak_to_155": float(time_to_limit("VM-S", 200.0)),
                 "t_stall_100C_to_155": fin(time_to_limit("VM-S", R["VM-S"]["cases"]["stall_100C"]["I"]))}
thermal_m020.P = P
print("연습문제", R["exercise"])

# 총괄 기준값(ref_m0.json)과 같은 이름의 값
R["ref_compare"] = {n: {"cont_I_cont": R[n]["cont_I"], "cont_P_loss": R[n]["cont_P_loss"], "cont_R_hot": R[n]["cont_R_hot"],
                        "cont_T_cont": R[n]["cont_T_20C"], "k": R[n]["k_20C"], "k_at_100C": R[n]["k_100C"],
                        "T_peak": R[n]["T_peak_20C"]} for n in ("VM-S", "VM-L")}

for n in ("VM-S", "VM-L"):
    d = R[n]
    print(f"{n}: C_th {d['C_th_JperK']:.0f} J/K, R(155 °C) {d['R_155C']:.6f} ohm, 연속 전류 {d['cont_I']:.4f} A, 열 {d['cont_P_loss']:.1f} W")
    print(f"  연속 토크 자석 20 °C {d['cont_T_20C']:.4f} N·m, 100 °C {d['cont_T_100C']:.4f} N·m, 정지 요구 {d['T_stall']:.4f} N·m (차 {d['cont_T_100C_minus_T_stall']:+.4f})")
    for c, e in d["cases"].items():
        print(f"  {c}: I {e['I']:.4f} A ({e['I_over_cont']:.4f}배), 토크 {e['T_20C']:.4f}/{e['T_100C']:.4f} N·m, 155 °C까지 수치 {e['t_to_155']} s, 해석해 {e['t_to_155_analytic']} s, 차 {e['abs_diff_s']}")
        print(f"     평형 {e['steady_winding_C']}, 동손 40 °C {e['loss_at_40C_W']:.1f} W, 155 °C {e['loss_at_155C_W']:.1f} W, 빠지는 열 {e['heat_out_at_155C_W']:.1f} W, I²R20·α·R_th {e['runaway_ratio_I2R20aRth']:.4f}")
        print(f"     R20 고정 {e['t_to_155_R20_fixed']} s (해석해 {e['t_to_155_R20_fixed_analytic']}, 평형 {e['steady_winding_C_R20_fixed']}), R(155 °C) 고정 {e['t_to_155_R155_fixed']} s")
    print(f"  곡선 60점: 해석해와의 최대 상대 차 {d['curve']['max_rel_diff_vs_analytic']:.3e}")
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
