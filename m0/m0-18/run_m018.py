"""M0-18 전체 계산. 본문 코드(linear_m018.py)의 결과에 저항 전압, 감은 수를 바꾼 경우,
스크류 쪽 힘·속도, 그림용 힘-속도 경계를 더해 results.json에 쓴다. 모든 장치 값은 가정이다."""
import json, math
import numpy as np
import m0_motor as mm
from linear_m018 import P, F_TARGET, device, direct

NAMES = {"voice_coil": "보이스코일", "linear_motor": "선형 모터"}
out = {"F_target_N": F_TARGET}

# 1. 두 장치: 최대 힘, 이동 질량만 밀 때의 가속도, 최대 힘일 때 동손, 속도 한계
for key, name in NAMES.items():
    d = P[key]; r = device(d)
    r["U_R_at_Imax"] = d["R_ohm"] * d["I_max_A"]           # 멈춘 채 최대 전류일 때 저항 전압
    r["Kf"] = d["Kf_NperA"]; r["m"] = d["m_kg"]; r["R"] = d["R_ohm"]; r["I_max"] = d["I_max_A"]
    r["U"] = d["V_supply"]; r["L"] = d["L_H"]; r["tau_e"] = d["L_H"] / d["R_ohm"]
    # 같은 Kf와 R로 20 kN을 직접 구동할 때
    I, loss = direct(d, F_TARGET)
    r["direct_I"] = I; r["direct_loss"] = loss; r["direct_U_R"] = I * d["R_ohm"]
    r["direct_I_over_Imax"] = I / d["I_max_A"]; r["direct_F_over_Fmax"] = F_TARGET / r["F"]
    out[key] = r

# 2. VM-S + 리드 5 mm 스크류(효율 0.85, 감속기 없음)로 20 kN을 낼 때 (등가 DC 모델)
t = P["targets"]["S"]; tp = mm.target_motor_point(P, "S"); m = mm.motor(P, "VM-S")
I_s = tp["T_stall"] / m["k"]
gain = 2 * math.pi * t["eta_screw"] / t["lead_m"]          # 모터 토크 1 N·m가 너트에서 내는 힘 [N]
out["screw"] = dict(T_stall=tp["T_stall"], k=m["k"], R=m["R"], I=I_s, loss=I_s**2 * m["R"],
                    U_R=I_s * m["R"], Umax=m["Umax"], gain_N_per_Nm=gain, Kf_equiv=m["k"] * gain,
                    n0_rpm=m["n0_rpm"], v0_nut=m["w0"] * t["lead_m"] / (2 * math.pi),
                    v_noload_req=t["noload_v_mps"], lead=t["lead_m"], eta=t["eta_screw"])
lm = out["linear_motor"]
out["ratio_loss_lm_over_screw"] = lm["direct_loss"] / out["screw"]["loss"]
out["ratio_loss_vc_over_screw"] = out["voice_coil"]["direct_loss"] / out["screw"]["loss"]
out["ratio_I_lm_over_screw"] = lm["direct_I"] / I_s
out["ratio_loss_lm_20k_over_2k"] = lm["direct_loss"] / lm["loss"]
# 같은 힘에서 동손 = (힘 / (추력 상수/√R))². 추력 상수/√R [N/√W]
out["fom_lm"] = lm["Kf"] / math.sqrt(lm["R"])
out["fom_screw"] = out["screw"]["Kf_equiv"] / math.sqrt(out["screw"]["R"])
out["fom_ratio_sq"] = (out["fom_screw"] / out["fom_lm"])**2

# 3. 감은 수를 s배로 바꾼 선형 모터(추력 상수 s배, 저항 s²배)로 20 kN을 낼 때
out["turns"] = []
for s in (0.5, 1.0, 2.0):
    Kf, R = lm["Kf"] * s, lm["R"] * s**2
    I = F_TARGET / Kf
    out["turns"].append(dict(scale=s, Kf=Kf, R=R, I=I, loss=I**2 * R, U_R=I * R))

# 4. 그림용 힘-속도 경계: F(v) = min(Kf*I_max, Kf*(U - Kf*v)/R), 0 <= v <= U/Kf
for key in NAMES:
    r = out[key]
    v = np.linspace(0.0, r["v_I0"], 241)
    F = np.minimum(r["F"], r["Kf"] * (r["U"] - r["Kf"] * v) / r["R"])
    out[key]["env_v"] = [round(float(x), 6) for x in v]
    out[key]["env_F"] = [round(float(x), 6) for x in F]

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)

print("[1] 두 장치 (등가 모델, 정상상태, 모든 값은 가정)")
for key, name in NAMES.items():
    r = out[key]
    print(f"{name}: 추력 상수 {r['Kf']:.0f} N/A, 이동 질량 {r['m']} kg, R {r['R']} Ω, 최대 전류 {r['I_max']:.0f} A, 전원 {r['U']:.0f} V")
    print(f"  최대 힘 {r['F']:.0f} N, 가속도 {r['a']:.0f} m/s², 동손 {r['loss']:.0f} W, 저항 전압 {r['U_R_at_Imax']:.0f} V")
    print(f"  속도 한계 {r['v_Imax']:.2f} m/s(최대 전류), {r['v_I0']:.2f} m/s(전류 0), L/R {r['tau_e'] * 1e3:.2f} ms")
print("[2] 20 kN 직접 구동 (같은 추력 상수와 R)")
for key, name in NAMES.items():
    r = out[key]
    print(f"{name}: 전류 {r['direct_I']:.0f} A (최대 전류의 {r['direct_I_over_Imax']:.0f}배), "
          f"동손 {r['direct_loss']:.0f} W, 저항 전압 {r['direct_U_R']:.0f} V")
sc = out["screw"]
print(f"VM-S + 스크류: 토크 {sc['T_stall']:.2f} N·m, 전류 {sc['I']:.2f} A, 동손 {sc['loss']:.1f} W, "
      f"저항 전압 {sc['U_R']:.2f} V (전압 한계 {sc['Umax']:.2f} V)")
print(f"동손 비: 선형 모터/스크류 {out['ratio_loss_lm_over_screw']:.1f}, 보이스코일/스크류 {out['ratio_loss_vc_over_screw']:.0f}, "
      f"선형 모터 20 kN/2 kN {out['ratio_loss_lm_20k_over_2k']:.0f}")
print(f"전류 비: 선형 모터/VM-S {out['ratio_I_lm_over_screw']:.2f}")
print(f"추력 상수/√R: 선형 모터 {out['fom_lm']:.1f}, 스크류 너트 쪽 {out['fom_screw']:.1f} N/√W, 비의 제곱 {out['fom_ratio_sq']:.1f}")
print(f"스크류: 토크 1 N·m당 너트 힘 {sc['gain_N_per_Nm']:.1f} N, 너트에서 본 추력 상수 {sc['Kf_equiv']:.1f} N/A, "
      f"무부하 너트 속도 {sc['v0_nut']:.4f} m/s ({sc['n0_rpm']:.0f} rpm), 요구 {sc['v_noload_req']} m/s")
print("[3] 감은 수를 바꾼 선형 모터로 20 kN")
for x in out["turns"]:
    print(f"  배율 {x['scale']}: 추력 상수 {x['Kf']:.0f} N/A, R {x['R']:.3f} Ω, 전류 {x['I']:.0f} A, "
          f"동손 {x['loss']:.0f} W, 저항 전압 {x['U_R']:.0f} V")
print("[본문 코드 출력]")
import runpy; runpy.run_path("linear_m018.py", run_name="__main__")
