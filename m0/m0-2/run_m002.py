"""M0-2 전체 계산. 본문 코드(power_m002.py)를 실행하고, 같은 축 파워의 속도별 토크, 감속기·스크류 손실,
단위를 잘못 넣었을 때의 배수, 공개 수치 두 개(Moog 열 2, SABCA VEGA 1단)의 F·v 검산을 results.json에 쓴다."""
import json, math, runpy
import m0_motor as mm
import power_m002 as pw

print("$ python3 power_m002.py")
runpy.run_path("power_m002.py", run_name="__main__")
print()
print("$ python3 run_m002.py (나머지 계산)")

P = mm.load(); U = P["units"]; t = P["targets"]["L"]
eta = t["eta_screw"] * t["eta_gear"]
w_work = pw.rpm_to_rads(pw.n_work)
R = {"P_load_W": pw.P_load, "P_shaft_W": pw.P_shaft, "eta_total": eta, "shaft_over_load": pw.P_shaft / pw.P_load,
     "loss_W": pw.P_shaft - pw.P_load, "loss_over_shaft": (pw.P_shaft - pw.P_load) / pw.P_shaft,
     "n_work_rpm": pw.n_work, "w_work_rads": w_work, "T_work_Nm": pw.T_work,
     "screw_rev_per_s": t["work_v_mps"] / t["lead_m"], "screw_rpm": t["work_v_mps"] / t["lead_m"] * 60}

# 감속기(효율 0.95) 다음 스크류(효율 0.85) 순서로 파워가 줄어든다고 본 가정 값
P_gear_out = pw.P_shaft * t["eta_gear"]
R["chain"] = {"P_shaft_W": pw.P_shaft, "P_gear_out_W": P_gear_out, "gear_loss_W": pw.P_shaft - P_gear_out,
              "P_screw_out_W": P_gear_out * t["eta_screw"], "screw_loss_W": P_gear_out - P_gear_out * t["eta_screw"]}

# 같은 축 파워에서 모터 속도별 토크. 리드 10 mm, 0.2 m/s에서 그 속도가 되는 감속비를 함께 적는다
rows = []
for n in (1200, 2400, 4800, 9600):
    w = pw.rpm_to_rads(n)
    rows.append({"n_rpm": n, "w_rads": w, "T_Nm": pw.P_shaft / w, "ratio_lead10": n / R["screw_rpm"],
                 "P_check_W": (pw.P_shaft / w) * w})
R["const_power"] = rows
R["T_ratio_1200_over_9600"] = rows[0]["T_Nm"] / rows[3]["T_Nm"]

# 단위: 1 N·m로 1초에 한 바퀴, rpm을 그대로 넣었을 때의 값과 배수, kW·rpm으로 바로 쓰는 계수
R["units"] = {"W_at_1Nm_1rps": 1.0 * pw.rpm_to_rads(60), "W_at_1Nm_2rps": 1.0 * pw.rpm_to_rads(120), "rpm_4800_rev_per_s": 4800 / 60, "rads_per_rpm": pw.rpm_to_rads(1),
              "rpm_per_rads": 60 / (2 * math.pi), "wrong_P_over_n": pw.P_shaft / pw.n_work,
              "wrong_factor": pw.T_work / (pw.P_shaft / pw.n_work), "T_from_kW_rpm_coeff": 1000 * 60 / (2 * math.pi),
              "mm_rpm_to_rads_diff": abs(mm.rpm_to_rads(pw.n_work) - w_work)}

# 공개 수치 검산(원래 단위를 남기고 코드로 환산)
F2 = 20000 * U["lbf_N"]; v2 = 6.78 * U["in_m"]; hp2 = 20.5 * U["hp_W"]
R["moog_col2"] = {"F_lbf": 20000, "v_in_per_s": 6.78, "hp": 20.5, "stall_lbf": 21727, "F_N": F2, "v_mps": v2,
                  "Fv_W": F2 * v2, "hp_W": hp2, "Fv_over_hp": F2 * v2 / hp2, "stall_N": 21727 * U["lbf_N"]}
R["sabca_vega_stage1"] = {"stall_kN": 100.0, "noload_mm_per_s": 400.0, "output_kW_one_of_2x": 16.0,
                          "stall_x_noload_kW": 100.0 * 0.400, "output_over_product": 16.0 / (100.0 * 0.400),
                          "product_over_output": (100.0 * 0.400) / 16.0}

# 연습문제 정답: 소형 S 목표의 축 파워에서 모터 속도 750, 1500 rpm의 토크
s = P["targets"]["S"]
P_S = s["work_N"] * s["work_v_mps"] / (s["eta_screw"] * s["eta_gear"])
R["exercise_S"] = {"P_shaft_W": P_S, "T_750_Nm": P_S / pw.rpm_to_rads(750), "T_1500_Nm": P_S / pw.rpm_to_rads(1500)}

# 총괄 기준값(ref_m0.json의 target_L)과 같은 식인 m0_motor.target_motor_point의 값
ref = mm.target_motor_point(P, "L")
R["ref_target_L"] = {"P_work": ref["P_work"], "P_load_work": ref["P_load_work"], "T_work": ref["T_work"], "n_work": ref["n_work"],
                     "diff_P_work": abs(ref["P_work"] - pw.P_shaft), "diff_T_work": abs(ref["T_work"] - pw.T_work)}

for k, v in R.items():
    print(k, v)
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
