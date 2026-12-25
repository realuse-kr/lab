"""M0-5 전체 계산. 공극과 자석 온도에 따른 영구자석 동작점(Bm, Hm), 교점의 수치 확인, 토크 상수 k의 변화.
실행: python3 run_m005.py > output.txt  (results.json도 함께 만든다)"""
import json
import numpy as np
import m0_motor as mm
from operating_point_m005 import GAPS, MG, MU0, P, TEMPS, main, operating_point

main()                                            # 본문 코드의 출력
print()

R = {"mu0": MU0, "Br20_T": MG["Br20_T"], "mu_r": MG["mu_r"], "alpha_Br_per_K": MG["alpha_Br_per_K"],
     "hm_m": MG["hm_m"], "temps_C": list(TEMPS), "gaps_m": list(GAPS)}
Br = {tc: mm.Br_at(P, tc) for tc in TEMPS}
R["Br_T"] = {str(tc): Br[tc] for tc in TEMPS}
R["permeance_coefficient_hm_over_g"] = {f"{g * 1e3:.1f}mm": MG["hm_m"] / g for g in GAPS}
grid = {f"{g * 1e3:.1f}mm": {str(tc): dict(zip(("Bm_T", "Hm_Apm"), operating_point(Br[tc], g))) for tc in TEMPS} for g in GAPS}
R["operating_point"] = grid

# 확인 1: 두 직선을 연립방정식으로 풀어 닫힌 식의 교점과 비교한다
# [1, -mu0*mu_r][B, H]^T = Br,  [1, mu0*hm/g][B, H]^T = 0
dB, dH, res_load, dk = 0.0, 0.0, 0.0, 0.0
for g in GAPS:
    for tc in TEMPS:
        A = np.array([[1.0, -MU0 * MG["mu_r"]], [1.0, MU0 * MG["hm_m"] / g]])
        B_num, H_num = np.linalg.solve(A, np.array([Br[tc], 0.0]))
        Bm, Hm = operating_point(Br[tc], g)
        dB = max(dB, abs(B_num - Bm)); dH = max(dH, abs(H_num - Hm))
        res_load = max(res_load, abs(Bm + MU0 * MG["hm_m"] / g * Hm))          # 부하선 위에 있는지
        dk = max(dk, abs(Bm - mm.gap_flux_density(Br[tc], MG["mu_r"], g, MG["hm_m"])))
R["check"] = {"max_abs_diff_B_solve_T": dB, "max_abs_diff_H_solve_Apm": dH,
              "max_load_line_residual_T": res_load, "max_abs_diff_vs_gap_flux_density_T": dk}

# 확인 2: 공극마다 Bm/Br가 온도와 상관없이 같은지
ratio = {k: [grid[k][str(tc)]["Bm_T"] / Br[tc] for tc in TEMPS] for k in grid}
R["Bm_over_Br"] = {k: v[0] for k, v in ratio.items()}
R["check"]["max_spread_Bm_over_Br"] = max(max(v) - min(v) for v in ratio.values())

# 공극 1.0 mm에서 온도에 따른 변화와 토크 상수 k
g1 = grid["1.0mm"]
R["g1mm_vs_20C_percent"] = {str(tc): {"Br": 100 * (Br[tc] / Br[20] - 1), "Bm": 100 * (g1[str(tc)]["Bm_T"] / g1["20"]["Bm_T"] - 1),
                                     "Hm": 100 * (g1[str(tc)]["Hm_Apm"] / g1["20"]["Hm_Apm"] - 1)} for tc in TEMPS}
R["k"] = {}
for name, key in (("VM-S", "S"), ("VM-L", "L")):
    m = P["motors"][name]
    k = {str(tc): mm.motor(P, name, float(tc))["k"] for tc in TEMPS}
    k_from_Bm = {str(tc): m["N_eff"] * g1[str(tc)]["Bm_T"] * m["l_stack_m"] * m["r_gap_m"] for tc in TEMPS}
    Tw = mm.target_motor_point(P, key)["T_work"]
    R["k"][name] = {"k_Nm_per_A": k, "k_ratio_to_20C": {key_: v / k["20"] for key_, v in k.items()},
                    "max_abs_diff_k_from_Bm": max(abs(k[key_] - k_from_Bm[key_]) for key_ in k),
                    "T_work_Nm": Tw, "I_work_A": {key_: Tw / v for key_, v in k.items()}}
s = R["k"]["VM-S"]
s["I_work_increase_100C_percent"] = 100 * (s["I_work_A"]["100"] / s["I_work_A"]["20"] - 1)
R["gap_1_to_2mm_20C_Bm_drop_percent"] = 100 * (1 - grid["2.0mm"]["20"]["Bm_T"] / grid["1.0mm"]["20"]["Bm_T"])

print("h_m/g (부하선 기울기 / mu0):", {k: round(v, 3) for k, v in R["permeance_coefficient_hm_over_g"].items()})
print("Bm/Br (온도와 무관):", {k: round(v, 4) for k, v in R["Bm_over_Br"].items()})
print(f"공극 1 mm -> 2 mm (20 °C)에서 Bm 감소 {R['gap_1_to_2mm_20C_Bm_drop_percent']:.1f} %")
for tc in TEMPS:
    c = R["g1mm_vs_20C_percent"][str(tc)]
    print(f"공극 1.0 mm, {tc:3d} °C: Bm {g1[str(tc)]['Bm_T']:.4f} T, Hm {g1[str(tc)]['Hm_Apm'] / 1e3:.1f} kA/m, "
          f"20 °C 대비 Br {c['Br']:+.1f} %, Bm {c['Bm']:+.1f} %, Hm {c['Hm']:+.1f} %")
for name in ("VM-S", "VM-L"):
    d = R["k"][name]
    print(name, "k [N·m/A]:", {key_: round(v, 4) for key_, v in d["k_Nm_per_A"].items()},
          "일하는 점 전류 [A]:", {key_: round(v, 2) for key_, v in d["I_work_A"].items()})
print(f"VM-S 일하는 점 {s['T_work_Nm']:.2f} N·m의 전류: 100 °C에서 20 °C보다 {s['I_work_increase_100C_percent']:.1f} % 많다")
print("확인:", {k: f"{v:.1e}" for k, v in R["check"].items()},
      "k와 N_eff·Bm·l·r 차이:", {n: f"{R['k'][n]['max_abs_diff_k_from_Bm']:.1e}" for n in R["k"]})

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, sort_keys=True)
