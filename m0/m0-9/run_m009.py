"""M0-9 전체 계산. VM-S의 토크-속도 직선, 순시 최대 전류로 자른 한계, 목표 점 확인, 시간 영역 적분으로 정상상태 확인.
등가 DC 모델(U = R·I + k·ω, T = k·I), 마찰 0, 자석 20 °C. 결과는 results.json."""
import json
import numpy as np
from scipy.integrate import solve_ivp
import m0_motor as mm

P = mm.load()
m = mm.motor(P, "VM-S")
k, R, U, L, J = m["k"], m["R"], m["Umax"], m["L"], m["J"]
I_peak = P["motors"]["VM-S"]["I_peak_A"]
tp = mm.target_motor_point(P, "S")           # 소형 S 목표를 모터 축 값으로 바꾼 것
rpm, rads = mm.rads_to_rpm, mm.rpm_to_rads


def line_T(U_, w):
    """전압 U_에서 각속도 w일 때 직선 위 토크 T = k(U_ − k·w)/R"""
    return k * (U_ - k * w) / R


def line_w(U_, T):
    """전압 U_에서 토크 T일 때 직선 위 각속도 w = U_/k − R·T/k²"""
    return U_ / k - R * T / k**2


T_pk = k * I_peak
w_c = (U - R * I_peak) / k
w_work = rads(tp["n_work"])
U_work = R * tp["T_work"] / k + k * w_work   # 일하는 점을 지나는 직선의 전압
R_ = {
    "conditions": {"motor": "VM-S", "magnet_C": 20.0, "k": k, "R": R, "Umax": U, "Vdc": P["motors"]["VM-S"]["Vdc"],
                   "I_peak": I_peak, "L": L, "J": J, "friction": 0.0},
    "line_Umax": {"w0": U / k, "n0_rpm": rpm(U / k), "I_stall": U / R, "T_stall": k * U / R,
                  "slope_rads_per_Nm": R / k**2, "slope_rpm_per_Nm": rpm(R / k**2)},
    "current_limit": {"I_peak": I_peak, "T_peak": T_pk, "w_corner": w_c, "n_corner_rpm": rpm(w_c),
                      "T_peak_over_T_stall": T_pk / (k * U / R), "T_stall_over_T_peak": (k * U / R) / T_pk,
                      "I_stall_over_I_peak": (U / R) / I_peak},
    "target_S": {"T_work": tp["T_work"], "n_work": tp["n_work"], "T_stall": tp["T_stall"], "n_noload": tp["n_noload"],
                 "I_work": tp["T_work"] / k, "I_stall_req": tp["T_stall"] / k,
                 "U_work": U_work, "U_work_over_Umax": U_work / U,
                 "n_line_at_T_work_rpm": rpm(line_w(U, tp["T_work"])),
                 "T_line_at_n_work": line_T(U, w_work), "T_limit_at_n_work": min(line_T(U, w_work), T_pk),
                 "T_line_at_n_noload": line_T(U, rads(tp["n_noload"])),
                 "work_inside": bool(tp["T_work"] <= min(line_T(U, w_work), T_pk)),
                 "stall_inside": bool(tp["T_stall"] <= min(line_T(U, 0.0), T_pk)),
                 "noload_inside": bool(tp["n_noload"] <= rpm(U / k))},
    "line_Uwork": {"U": U_work, "n0_rpm": rpm(U_work / k), "T_stall": k * U_work / R, "I_stall": U_work / R,
                   "slope_rpm_per_Nm": rpm(R / k**2)},
}

# 시간 영역 확인: L di/dt = U − R·i − k·ω, J dω/dt = k·i − T_load 를 정지 상태에서 적분해 0.05 s 뒤 속도를 직선과 비교한다.
# 정상상태 식만 확인하려는 계산이라 전류 한계는 넣지 않았다(출발 직후 전류는 200 A를 넘는다).
loads = [0.0, 10.0, 20.0, 30.0, 40.0, T_pk]
ode = []
for TL in loads:
    f = lambda t, x: [(U - R * x[0] - k * x[1]) / L, (k * x[0] - TL) / J]
    s = solve_ivp(f, (0.0, 0.05), [0.0, 0.0], method="Radau", rtol=1e-10, atol=1e-12)
    ode.append({"T_load": TL, "n_end_rpm": rpm(s.y[1, -1]), "n_line_rpm": rpm(line_w(U, TL)),
                "diff_rpm": rpm(s.y[1, -1]) - rpm(line_w(U, TL)), "I_end": s.y[0, -1], "I_line": TL / k})
R_["ode_check"] = {"t_end_s": 0.05, "points": ode, "max_abs_diff_rpm": max(abs(p["diff_rpm"]) for p in ode)}

# 연습문제: 직류 전압을 48 V로 낮추면(전압 한계 48/√2)
U48 = 48.0 / np.sqrt(2.0)
R_["exercise_Vdc48"] = {"Umax": U48, "n0_rpm": rpm(U48 / k), "n_corner_rpm": rpm((U48 - R * I_peak) / k),
                        "T_limit_at_n_work": min(line_T(U48, w_work), T_pk), "noload_inside": bool(tp["n_noload"] <= rpm(U48 / k))}

# 그림용 곡선(토크 축)
Tg = np.linspace(0.0, k * U / R, 361)
R_["curve"] = {"T": Tg.tolist(), "n_line_Umax_rpm": [rpm(line_w(U, T)) for T in Tg],
               "n_line_Uwork_rpm": [max(rpm(line_w(U_work, T)), 0.0) for T in Tg]}

for key, val in R_.items():
    if key == "curve":
        continue
    print(key, json.dumps(val, ensure_ascii=False))
json.dump(R_, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
