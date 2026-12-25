"""M0-6 전체 계산. 본문 코드(kt_ke_m006.py)를 실행하고, 등가 DC 모델의 전압·전류가 3상 값과 어떻게 이어지는지
세 상의 사인파로 확인한다. 결과는 results.json. 모든 모터 값은 m0_params.json의 가정 값이다."""
import json, math, runpy
import numpy as np
import m0_motor as mm

print("$ python3 kt_ke_m006.py")
g = runpy.run_path("kt_ke_m006.py")
print("\n$ python3 run_m006.py (전체 계산)")

P = mm.load(); d = mm.motor(P, "VM-S"); m = P["motors"]["VM-S"]
Kt, Ke, I, E, T, w = g["Kt"], g["Ke"], g["I"], g["E"], g["T"], g["w"]
R = {"motor": "VM-S", "Bg_T": g["Bg"], "l_m": g["l"], "r_m": g["r"], "N_eff": g["N"],
     "conductor": {"force_N_at_1A": g["F1"], "torque_Nm_at_1A": g["r"] * g["F1"], "emf_V_at_1radps": g["e1"]},
     "Kt_torque_side": Kt, "Ke_voltage_side": Ke, "Kt_minus_Ke": Kt - Ke, "k_m0_motor": d["k"],
     "units": {"rads_per_krpm": g["w_krpm"], "Ke_V_per_krpm": Ke * g["w_krpm"], "Ke_V_per_rpm": Ke * g["w_krpm"] / 1000.0}}

# 가정한 일하는 점의 전력 나눔: U = R*I + E (등가 DC 모델, 인덕턴스 전압 무시)
U = d["R"] * I + E
R["work"] = {"T_Nm": T, "n_rpm": g["tp"]["n_work"], "w_radps": w, "I_A": I, "E_V": E, "U_V": U,
             "UI_W": U * I, "I2R_W": I**2 * d["R"], "EI_W": E * I, "Tw_W": T * w, "EI_minus_Tw_W": E * I - T * w}
print(f"일하는 점: U = R·I + E = {d['R']} × {I:.2f} + {E:.2f} = {U:.2f} V")
print(f"  U·I = {U * I:.1f} W = I²R {I**2 * d['R']:.1f} W + E·I {E * I:.1f} W, T·ω = {T * w:.1f} W")

# 세 상의 사인파: 상전류를 그 상의 역기전력과 같은 위상으로 흘린다(Y 결선, 가정)
p, psi = m["p"], d["psi_f"]
fe = p * w / (2 * math.pi)                            # 전기 주파수 [Hz]
t = np.arange(3600) / 3600 / fe                       # 한 주기, 3600점(끝점 제외)
th = 2 * math.pi * fe * t
Eph_pk = p * w * psi                                  # 한 상 역기전력의 최댓값 [V]
Iph = I / math.sqrt(3); Iph_pk = math.sqrt(2) * Iph   # 상전류 실효값, 최댓값 [A]
sh = np.array([0, -2 * math.pi / 3, 2 * math.pi / 3])
e = Eph_pk * np.sin(th[None, :] + sh[:, None])        # e_a, e_b, e_c
i = Iph_pk * np.sin(th[None, :] + sh[:, None])        # i_a, i_b, i_c
rms = lambda x: float(np.sqrt(np.mean(x**2)))
eab = e[0] - e[1]                                     # 선간 역기전력(a, b 단자 사이)
pw = e * i; ptot = pw.sum(axis=0)
Eph_rms, Eab_rms, Iph_rms = rms(e[0]), rms(eab), rms(i[0])
T3 = float(ptot.mean()) / w                           # 세 상 전력의 합을 ω로 나눈 토크
R["three_phase"] = {"fe_Hz": fe, "period_ms": 1e3 / fe, "psi_f_Wb": psi, "Eph_peak_V": Eph_pk, "Eph_rms_V": Eph_rms,
                    "Eab_peak_V": float(np.max(eab)), "Eab_rms_V": Eab_rms, "Iph_rms_A": Iph_rms, "Iph_peak_A": Iph_pk,
                    "sqrt3_Iph_rms_A": math.sqrt(3) * Iph_rms, "phase_power_peak_W": float(pw[0].max()),
                    "phase_power_mean_W": float(pw[0].mean()), "sum_power_mean_W": float(ptot.mean()),
                    "sum_power_ripple_W": float(ptot.max() - ptot.min()), "T_from_sum_power_Nm": T3}
print(f"세 상(f_e = {fe:.1f} Hz): 상 역기전력 최댓값 {Eph_pk:.2f} V, 실효값 {Eph_rms:.2f} V, 선간 실효값 {Eab_rms:.2f} V")
print(f"  상전류 실효값 {Iph_rms:.2f} A, √3배 {math.sqrt(3) * Iph_rms:.2f} A, 세 상 전력 합 {ptot.mean():.1f} W"
      f" (출렁임 {ptot.max() - ptot.min():.1e} W), 토크 {T3:.2f} N·m")

# 전압·전류를 재는 기준에 따라 두 상수의 숫자가 어떻게 바뀌나
pairs = [("선간 실효값", Eab_rms, "√3 × 상전류 실효값", math.sqrt(3) * Iph_rms),
         ("선간 실효값", Eab_rms, "상전류 실효값", Iph_rms),
         ("상 실효값", Eph_rms, "상전류 실효값", Iph_rms),
         ("상 최댓값", Eph_pk, "상전류 최댓값", Iph_pk)]
R["bases"] = []
for vn, V, cn, C in pairs:
    row = {"voltage": vn, "current": cn, "Ke": V / w, "Kt": T3 / C, "Kt_over_Ke": (T3 / C) / (V / w),
           "VI_over_sum_power": V * C / float(ptot.mean())}
    R["bases"].append(row)
    print(f"  전압 {vn:6s} / 전류 {cn:12s}: Ke {row['Ke']:.4f}, Kt {row['Kt']:.4f}, Kt/Ke {row['Kt_over_Ke']:.4f},"
          f" 전압×전류/세 상 전력 {row['VI_over_sum_power']:.4f}")

# 연습문제 정답 확인용: VM-L로 바꾼 값
dL = mm.motor(P, "VM-L"); tL = mm.target_motor_point(P, "L"); wL = mm.rpm_to_rads(tL["n_work"])
IL = tL["T_work"] / dL["k"]
R["exercise_VM_L"] = {"k": dL["k"], "Ke_V_per_krpm": dL["k"] * g["w_krpm"], "I_A": IL, "E_V": dL["k"] * wL,
                      "EI_W": dL["k"] * wL * IL, "Tw_W": tL["T_work"] * wL}
print(f"연습(VM-L): k {dL['k']:.4f}, {dL['k'] * g['w_krpm']:.2f} V/krpm, I {IL:.2f} A, E {dL['k'] * wL:.2f} V,"
      f" E·I {dL['k'] * wL * IL:.1f} W, T·ω {tL['T_work'] * wL:.1f} W")

# 그림용 파형(한 주기를 361점으로 줄여 저장, 마지막 점은 첫 점과 같다)
k = np.r_[np.arange(0, 3600, 10), 0]
R["wave"] = {"t_ms": [float(x) for x in np.r_[t[::10], 1 / fe] * 1e3],
             "e": [[float(v) for v in row[k]] for row in e], "eab": [float(v) for v in eab[k]],
             "p": [[float(v) for v in row[k]] for row in pw], "ptot": [float(v) for v in ptot[k]]}
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
