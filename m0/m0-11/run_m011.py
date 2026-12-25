"""M0-11 전체 계산. 모터 상수 K_m = k/√R, 같은 동손의 토크, 같은 토크의 동손, 권선 155 °C의 K_m, 그림 데이터.
결과는 results.json, 화면 출력은 output.txt. m0_motor.py와 m0_params.json(가정 값)을 쓴다."""
import json, math
import numpy as np
from scipy.optimize import brentq
import m0_motor as mm
from km_m011 import P, loss_at_torque, main, torque_at_loss

print("## km_m011.py의 출력")
main()
print()
print("## 전체 계산")

T_S = mm.target_motor_point(P, "S")["T_work"]
R_out = {"loss_W": 100.0, "T_S_work": T_S, "motors": {}}
for name in ("VM-S", "VM-L"):
    d = mm.motor(P, name)
    k, R = d["k"], d["R"]
    Km = k / math.sqrt(R)
    I100 = math.sqrt(100.0 / R)
    # 다른 방법으로 확인: 전류를 바꿔 가며 I²R = 100 W가 되는 전류를 찾고 그때 k·I
    I_root = brentq(lambda I: I * I * R - 100.0, 0.0, 1000.0, xtol=1e-14)
    # 3상으로 되돌려 확인: 상전류 실효값 I/√3이 세 상의 저항 R에 흐를 때 동손
    I_ph = I100 / math.sqrt(3.0)
    # 권선 155 °C: 구리 저항 온도계수(가정)로 R을 올리고, k는 자석 20 °C 값 그대로
    T_w = P["motors"][name]["T_wmax_C"]
    R_hot = mm.R_at(R, P, T_w)
    Km_hot = k / math.sqrt(R_hot)
    R_out["motors"][name] = {
        "k": k, "R20": R, "Km": Km, "Km_ref": d["Km"], "Km_squared": Km ** 2,
        "I_at_100W": I100, "I_at_100W_brentq": I_root, "T_at_100W": torque_at_loss(Km, 100.0),
        "T_at_100W_kI": k * I_root, "I_phase_rms_at_100W": I_ph, "loss_3phase_at_100W": 3.0 * I_ph ** 2 * R,
        "loss_at_T_S_work": loss_at_torque(Km, T_S), "I_at_T_S_work": T_S / k,
        "T_winding_C": T_w, "R_hot": R_hot, "R_hot_over_R20": R_hot / R, "Km_hot": Km_hot,
        "Km_hot_over_Km": Km_hot / Km, "T_at_100W_hot": torque_at_loss(Km_hot, 100.0),
    }
S, L = R_out["motors"]["VM-S"], R_out["motors"]["VM-L"]
R_out["ratio_L_over_S"] = {
    "k": L["k"] / S["k"], "R20": L["R20"] / S["R20"], "sqrt_R20": math.sqrt(L["R20"] / S["R20"]),
    "Km": L["Km"] / S["Km"], "T_at_100W": L["T_at_100W"] / S["T_at_100W"], "I_at_100W": L["I_at_100W"] / S["I_at_100W"],
    "loss_at_T_S_work": L["loss_at_T_S_work"] / S["loss_at_T_S_work"], "Km_hot": L["Km_hot"] / S["Km_hot"],
    "loss_at_T_S_work_S_over_L": S["loss_at_T_S_work"] / L["loss_at_T_S_work"], "Km_squared": L["Km_squared"] / S["Km_squared"],
}
# 같은 전류(VM-S가 동손 100 W일 때의 전류)를 VM-L에 흘린 경우
I_same = S["I_at_100W"]
R_out["same_current"] = {"I": I_same, "T_S": S["k"] * I_same, "T_L": L["k"] * I_same,
                         "loss_S": I_same ** 2 * S["R20"], "loss_L": I_same ** 2 * L["R20"]}
# 기준값(ref_m0.json의 Km)과의 차이
ref = {"VM-S": 0.9846543891650726, "VM-L": 1.556803690149556}
R_out["ref_check"] = {n: R_out["motors"][n]["Km"] - ref[n] for n in ref}
# 그림 데이터: 전류에 따른 토크, 동손에 따른 토크
I_grid = np.linspace(0.0, 100.0, 101)
loss_grid = np.linspace(0.0, 400.0, 401)
R_out["grid"] = {"I_A": I_grid.tolist(), "loss_W": loss_grid.tolist(),
                 "T_vs_I": {n: (R_out["motors"][n]["k"] * I_grid).tolist() for n in ("VM-S", "VM-L")},
                 "T_vs_loss": {n: (R_out["motors"][n]["Km"] * np.sqrt(loss_grid)).tolist() for n in ("VM-S", "VM-L")}}

for name, m in R_out["motors"].items():
    print(name, {a: round(b, 6) for a, b in m.items()})
print("ratio_L_over_S", {a: round(b, 6) for a, b in R_out["ratio_L_over_S"].items()})
print("same_current", {a: round(b, 6) for a, b in R_out["same_current"].items()})
print("ref_check", R_out["ref_check"])
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R_out, f, ensure_ascii=False, indent=1)
