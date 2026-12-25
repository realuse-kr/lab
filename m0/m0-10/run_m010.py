"""M0-10 전체 계산. VM-S, U = U_max, T0 = 0.15 N·m(가정)에서 최대 출력점과 최고 효율점,
격자 탐색 확인, T0 = 0일 때의 효율, 전류 한계(순시 최대·연속)와의 비교. 결과는 results.json."""
import json
import math
import numpy as np
import m0_motor as mm
from efficiency_m010 import I_0, I_s, R, T0, U, e_max, k, main, p_max, point, prm

main()
F = lambda d: {a: float(b) for a, b in d.items()}
R_ = {"conditions": {"motor": "VM-S", "k": k, "R": R, "U": U, "Vdc": prm["motors"]["VM-S"]["Vdc"], "T0": T0,
                     "I_peak": prm["motors"]["VM-S"]["I_peak_A"], "magnet_C": 20.0, "R_at_C": 20.0},
      "I_stall": I_s, "I_noload": I_0, "max_power": F(p_max), "max_eff": F(e_max)}

# 토크-속도 직선의 두 끝(축 토크 기준): 정지 토크 k*I_s - T0, 무부하 속도 (U - R*I_0)/k
w_nl = (U - R * I_0) / k
R_["line"] = {"T_stall_out": k * I_s - T0, "w_noload": w_nl, "n_noload_rpm": mm.rads_to_rpm(w_nl),
              "half_T_stall_out": (k * I_s - T0) / 2, "half_n_noload_rpm": mm.rads_to_rpm(w_nl) / 2}

# 닫힌 식 확인: 정지 전류와 무부하 전류 사이를 200,001점으로 나눠 가장 큰 값을 찾는다
I = np.linspace(I_0, I_s, 200001)
g = point(I)
dI = I[1] - I[0]
R_["grid"] = {"points": len(I), "step_A": float(dI),
              "I_at_max_power": float(I[np.argmax(g["P_out"])]), "I_at_max_eff": float(I[np.argmax(g["eta"])]),
              "max_power": float(g["P_out"].max()), "max_eff": float(g["eta"].max())}

# 최고 효율점의 효율 (1 - sqrt(I_0/I_s))^2 와 두 손실의 차 R*I_0*I
R_["max_eff_formula"] = (1 - math.sqrt(I_0 / I_s)) ** 2
R_["loss_gap_formula"] = R * I_0 * e_max["I"]
R_["ratio_T_maxpower_over_maxeff"] = p_max["T"] / e_max["T"]

# 효율 90 % 이상인 전류 범위: x = I/I_s, x^2 - (0.1 + a) x + a = 0, a = I_0/I_s
a = I_0 / I_s
b = 0.1 + a
x1, x2 = (b - math.sqrt(b * b - 4 * a)) / 2, (b + math.sqrt(b * b - 4 * a)) / 2
R_["eta90_band"] = {"I_low": x1 * I_s, "I_high": x2 * I_s, "T_low": k * x1 * I_s - T0, "T_high": k * x2 * I_s - T0,
                    "n_low_rpm": point(x1 * I_s)["n"], "n_high_rpm": point(x2 * I_s)["n"],
                    "eta_check_low": point(x1 * I_s)["eta"], "eta_check_high": point(x2 * I_s)["eta"]}

# T0 = 0이면 효율 = 1 - I/I_s 이고 전류가 작을수록 커진다(무부하 끝으로 간다)
z = {f"{c:g}A": F(point(c, 0.0)) for c in (0.1, 1.0, 10.0, 20.97, 100.0)}
g0 = point(I, 0.0)
R_["T0_zero"] = {"eta_at": {c: v["eta"] for c, v in z.items()}, "one_minus_I_over_Is": {c: 1 - float(c[:-1]) / I_s for c in z},
                 "grid_I_at_max_eff": float(I[np.argmax(g0["eta"])]), "max_power_I": I_s / 2,
                 "max_power": F(point(I_s / 2, 0.0))}
R_["T0_015_eta_at"] = {c: point(float(c[:-1]))["eta"] for c in z if float(c[:-1]) > I_0}

# 전류 한계: 순시 최대 전류 200 A, 연속 전류(권선 155 °C의 정상상태, 저항 온도 보정)
cont = mm.continuous_current(prm, "VM-S")
R_["limits"] = {"I_peak": F(point(prm["motors"]["VM-S"]["I_peak_A"])), "I_cont": cont["I_cont"], "T_cont_kI": cont["T_cont"],
                "at_I_cont": F(point(cont["I_cont"])),
                "max_power_over_I_peak": p_max["I"] / prm["motors"]["VM-S"]["I_peak_A"],
                "max_power_over_I_cont": p_max["I"] / cont["I_cont"]}

# 공통 기준값(ref_m0.json의 VM-S와 같은 이름)
mm_ = mm.motor(prm, "VM-S")
R_["ref_check"] = {"k": mm_["k"], "R": mm_["R"], "Umax": mm_["Umax"], "I_stall_volt": mm_["I_stall_volt"],
                   "T_stall_volt": mm_["T_stall_volt"], "w0": mm_["w0"], "n0_rpm": mm_["n0_rpm"], "I_peak": mm_["I_peak"],
                   "T_peak": mm_["T_peak"], "cont_I_cont": cont["I_cont"], "cont_T_cont": cont["T_cont"]}

# 연습문제: T0를 0.30 N·m로 두 배 하면 최고 효율점은?
T0x = 0.30
Ix0 = T0x / k
R_["exercise_T0_030"] = {"T0": T0x, "I_noload": Ix0, "max_eff": F(point(math.sqrt(Ix0 * I_s), T0x)),
                         "max_eff_formula": (1 - math.sqrt(Ix0 / I_s)) ** 2, "max_power": F(point((I_s + Ix0) / 2, T0x))}

# 그림용 곡선
Il = np.linspace(I_0, I_s, 601)
gl = point(Il)
Ig = np.geomspace(0.2, I_s * 0.999, 400)
gg, gz = point(Ig), point(Ig, 0.0)
L = lambda x: [float(v) for v in x]
R_["curves"] = {"lin_I": L(Il), "lin_P_out": L(gl["P_out"]), "lin_eta": L(gl["eta"]), "lin_T": L(gl["T"]),
                "log_I": L(Ig), "log_eta": L(gg["eta"]), "log_eta_T0_zero": L(gz["eta"]), "log_cu": L(gg["cu"]), "log_t0": L(gg["t0"])}

for key, v in R_.items():
    if key != "curves":
        print(key, v)
json.dump(R_, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
