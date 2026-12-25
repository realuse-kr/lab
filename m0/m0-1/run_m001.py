"""M0-1 전체 계산. 대형 L·소형 S의 모터 축 값, 공개값 검산 두 개, 단위 환산, 회전형 한 줄.
공개 수치는 각 문서의 쪽·표에서 옮긴 값이다(README 참고). 리드·감속비·효율·일하는 점은 가정이다."""
import json
import math
import m0_motor as mm
from motor_axis_m001 import to_motor

P = mm.load()
U = P["units"]
R = {}

# 1. 직선형 목표를 모터 축 값으로 (motor_axis_m001.to_motor)
for key in ("L", "S"):
    t = P["targets"][key]
    eta = t["eta_screw"] * t["eta_gear"]
    mech = (t["lead_m"], t["ratio"], eta)
    T_stall, _ = to_motor(t["stall_N"], 0.0, *mech)
    T_work, n_work = to_motor(t["work_N"], t["work_v_mps"], *mech)
    _, n_noload = to_motor(0.0, t["noload_v_mps"], *mech)
    d = dict(stall_kN=t["stall_N"] / 1e3, noload_mmps=t["noload_v_mps"] * 1e3, work_kN=t["work_N"] / 1e3,
             work_mmps=t["work_v_mps"] * 1e3, lead_mm=t["lead_m"] * 1e3, ratio=t["ratio"],
             eta_screw=t["eta_screw"], eta_gear=t["eta_gear"], eta_total=eta,
             T_stall=T_stall, T_work=T_work, n_work=n_work, n_noload=n_noload,
             screw_rps_noload=t["noload_v_mps"] / t["lead_m"],
             P_load_work=t["work_N"] * t["work_v_mps"], P_work=T_work * mm.rpm_to_rads(n_work),
             work_over_stall_force=t["work_N"] / t["stall_N"], work_over_noload_speed=t["work_v_mps"] / t["noload_v_mps"],
             T_work_over_T_stall=T_work / T_stall)
    ref = mm.target_motor_point(P, key)                       # 공통 모듈의 같은 계산과 대조
    d["max_abs_diff_vs_m0_motor"] = max(abs(d[k] - ref[k]) for k in ref)
    R[f"target_{key}"] = d

# 2. SABCA VEGA 표 1(2쪽): 출력 1개분 / (정지 추력 x 무부하 속도)
sabca = {"stage": [1, 2, 3, 4], "stall_kN": [100.0, 30.0, 20.0, 2.5], "noload_mmps": [400.0, 275.0, 125.0, 80.0],
         "output_each_kW": [16.0, 5.4, 1.1, 0.14], "vmin_V": [270, 135, 45, 45], "vmax_V": [410, 210, 75, 75]}
prod = [f * v / 1e3 for f, v in zip(sabca["stall_kN"], sabca["noload_mmps"])]      # kN x m/s = kW
sabca["stall_x_noload_kW"] = prod
sabca["ratio"] = [o / p for o, p in zip(sabca["output_each_kW"], prod)]
sabca["product_over_output"] = [p / o for o, p in zip(sabca["output_each_kW"], prod)]
sabca["ratio_min"], sabca["ratio_max"] = min(sabca["ratio"]), max(sabca["ratio"])
R["sabca_vega"] = sabca

# 3. ISRO 40 kN 구동기(리드 10 mm, 감속기 없음): 효율 1의 이상적 토크와 공개 최대 토크 69 N·m
T_ideal, _ = to_motor(40000.0, 0.0, 0.010, 1.0, 1.0)
R["isro"] = {"T_ideal": T_ideal, "T_public_max": 69.0, "ideal_over_public": T_ideal / 69.0,
             "speed_800rpm_mmps": 800 / 60 * 10.0, "speed_1500rpm_mmps": 1500 / 60 * 10.0,
             "table_noload_mmps": [135.0, 250.0]}

# 4. Moog 데이터시트 2쪽 환산 (lbf, in, hp -> N, m, W)
lbf, inch, hp = U["lbf_N"], U["in_m"], U["hp_W"]
R["moog"] = {"col2_stall_kN": 21727 * lbf / 1e3, "col2_kW": 20.5 * hp / 1e3,
             "col2_pp_kN": 20000 * lbf / 1e3, "col2_pp_mmps": 6.78 * inch * 1e3,
             "col2_pp_FxV_kW": 20000 * lbf * 6.78 * inch / 1e3,
             "col3_stall_kN": 11800 * lbf / 1e3, "col5_stall_kN": 3190 * lbf / 1e3,
             "flap_stall_kNm": 255000 * lbf * inch / 1e3, "flap_work_kNm": 127500 * lbf * inch / 1e3,
             "fin_stall_Nm": 3000 * lbf * inch, "fin_work_Nm": 2000 * lbf * inch}

# 5. 회전형 한 줄: 출력축 일하는 점 -> 모터 축 (감속비·효율 가정)
for key in ("R", "r"):
    t = P["targets"][key]
    n_m = t["work_degps"] / 360.0 * 60.0 * t["ratio"]
    T_m = t["work_Nm"] / t["ratio"] / t["eta"]
    R[f"target_{key}"] = {"stall_Nm": t["stall_Nm"], "work_Nm": t["work_Nm"], "work_degps": t["work_degps"],
                          "ratio": t["ratio"], "eta": t["eta"], "n_out_rpm": t["work_degps"] / 6.0,
                          "n_motor_rpm": n_m, "T_motor": T_m, "P_motor": T_m * mm.rpm_to_rads(n_m),
                          "P_out": t["work_Nm"] * math.radians(t["work_degps"])}

# 6. 연습문제: 대형 L의 리드를 20 mm로 바꾸면 (감속비 4, 효율 0.8075 그대로)
t = P["targets"]["L"]; eta = t["eta_screw"] * t["eta_gear"]
T20, _ = to_motor(t["stall_N"], 0.0, 0.020, t["ratio"], eta)
_, n20 = to_motor(0.0, t["noload_v_mps"], 0.020, t["ratio"], eta)
R["exercise_lead20mm"] = {"T_stall": T20, "n_noload": n20}

for k, v in R.items():
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
