"""M0-3 전체 계산. 본문 코드를 실행한 뒤, 본문·그림·연습문제에 쓴 값을 results.json에 저장한다."""
import json, math, runpy
import numpy as np
import m0_motor as mm
from lorentz_torque_m003 import Bg, N, P, conductor_forces, l, m, r

print("$ python3 lorentz_torque_m003.py")
runpy.run_path("lorentz_torque_m003.py", run_name="__main__")
print("$ (run_m003.py의 나머지 계산)")

tp = mm.target_motor_point(P, "S")
k = N * Bg * l * r
I_work = tp["T_work"] / k

pos1, F1 = conductor_forces(1.0)
T_each_1 = np.cross(pos1, F1)[:, 2]                  # 도체마다의 토크 [N·m], 1 A
radial_part = np.einsum("ij,ij->i", F1, pos1 / r)    # 힘의 반지름 방향 성분 [N]
pole = np.cos(m["p"] * np.arctan2(pos1[:, 1], pos1[:, 0]))   # 양수: N극 아래, 음수: S극 아래
posw, Fw = conductor_forces(I_work)
F_each_work = np.linalg.norm(Fw, axis=1)

R = {
    "Bg_T": Bg, "l_m": l, "r_m": r, "N_eff": N, "p": m["p"],
    "force_per_conductor_1A_N": Bg * l,
    "torque_per_conductor_1A_Nm": Bg * l * r,
    "k_product_NmPerA": k,
    "k_vector_sum_NmPerA": float(T_each_1.sum()),
    "k_difference": float(T_each_1.sum() - k),
    "torque_each_1A_min_max": [float(T_each_1.min()), float(T_each_1.max())],
    "force_radial_component_max_abs_N": float(np.max(np.abs(radial_part))),
    "conductors_under_N_S": [int(np.sum(pole > 0)), int(np.sum(pole < 0))],
    "T_work_Nm": tp["T_work"], "n_work_rpm": tp["n_work"],
    "I_work_A": I_work,
    "I_work_phase_rms_A": I_work / math.sqrt(3.0),
    "force_per_conductor_work_N": float(F_each_work.max()),
    "force_total_work_N": float(F_each_work.sum()),
    "torque_vector_sum_work_Nm": float(np.cross(posw, Fw)[:, 2].sum()),
    "T_stall_Nm": tp["T_stall"], "I_stall_A": tp["T_stall"] / k,
    "work_assumption": {k_: P["targets"]["S"][k_] for k_ in ("work_N", "work_v_mps", "lead_m", "eta_screw")},
}
R["torque_from_total_force_Nm"] = R["force_total_work_N"] * r
# 그림용: 0~80 A의 토크 직선
grid = np.linspace(0.0, 80.0, 81)
R["plot_I_A"] = grid.tolist()
R["plot_T_Nm"] = (k * grid).tolist()
# 연습문제: 공극 반지름을 0.044 m로 바꾼다
k_ex = N * Bg * l * 0.044
R["exercise_r_0p044"] = {"k_NmPerA": k_ex, "I_work_A": tp["T_work"] / k_ex, "k_ratio": k_ex / k}

for key in ("force_per_conductor_1A_N", "torque_per_conductor_1A_Nm", "k_product_NmPerA", "k_vector_sum_NmPerA",
            "k_difference", "torque_each_1A_min_max", "force_radial_component_max_abs_N", "conductors_under_N_S",
            "T_work_Nm", "I_work_A", "I_work_phase_rms_A", "force_per_conductor_work_N", "force_total_work_N",
            "torque_from_total_force_Nm", "torque_vector_sum_work_Nm", "T_stall_Nm", "I_stall_A", "exercise_r_0p044"):
    print(key, R[key])
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
