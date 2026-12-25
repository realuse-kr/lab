"""M0-14 전체 계산. VM-S 일하는 점의 상 페이저, 선간전압, 역률, 3상 입력 전력과 등가 DC 모델 U·I 비교,
한 전기 주기의 순시 전력, 인덕턴스를 10배로 바꾼 연습문제의 정답. 결과는 results.json."""
import json, math
import numpy as np
import m0_motor as mm
from three_phase_power_m014 import phase_power, report

P = mm.load(); m = mm.motor(P, "VM-S"); p = P["motors"]["VM-S"]["p"]
tp = mm.target_motor_point(P, "S")

print("== 본문 코드 (three_phase_power_m014.py) ==")
a, b = report()

print("\n== 상전압 페이저의 세 성분 (상전류 실효값을 0° 기준으로) ==")
print(f"기계 각속도 ω {a['w']:.4f} rad/s, 전기 각속도 ω_e = {p}·ω = {a['we']:.4f} rad/s")
print(f"역기전력 {a['E_ph']:.4f} V (0°), 저항 전압 R·I_ph {a['RI']:.4f} V (0°), "
      f"리액턴스 전압 X·I_ph {a['XI']:.4f} V (+90°)")
print(f"상전압 실수부 {a['E_ph'] + a['RI']:.4f} V, 허수부 {a['XI']:.4f} V, 크기 {a['V_ph']:.4f} V")

print("\n== 선간전압 ==")
dV = a["V_line"] - a["U"]
print(f"√3 × 상전압 {a['V_line']:.4f} V, 등가 DC 모델 U {a['U']:.4f} V, 차이 {dV:.4f} V ({dV / a['U'] * 100:.3f} %)")
print(f"리액턴스 0일 때 √3 × 상전압 - U = {b['V_line'] - b['U']:.2e} V")
print(f"전압 한계 U_max {m['Umax']:.2f} V")

print("\n== 전력의 몫 ==")
P_mech = a["T"] * a["w"]; P_cu = 3 * m["R"] * a["I_ph"] ** 2
print(f"기계 출력 T·ω {P_mech:.2f} W, 동손 3·R·I_ph² {P_cu:.2f} W, 합 {P_mech + P_cu:.2f} W")
print(f"3·E_ph·I_ph {3 * a['E_ph'] * a['I_ph']:.2f} W, 3상 입력 전력 - U·I = {a['P_in'] - a['UI']:.2e} W, "
      f"리액턴스 유무의 전력 차 {a['P_in'] - b['P_in']:.2e} W")
S_app = 3 * a["V_ph"] * a["I_ph"]
print(f"3·V_ph·I_ph (역률을 곱하기 전) {S_app:.2f} W, 역률 {a['pf']:.5f}")

print("\n== 한 전기 주기의 순시 값 (사인파, 2000점) ==")
N = 2000; Te = 2 * math.pi / a["we"]; t = np.arange(N) * Te / N
th = a["we"] * t; phi = math.radians(a["phi_deg"]); s = [0, -2 * math.pi / 3, 2 * math.pi / 3]
i_ph = np.array([math.sqrt(2) * a["I_ph"] * np.cos(th + d) for d in s])
v_ph = np.array([math.sqrt(2) * a["V_ph"] * np.cos(th + phi + d) for d in s])
p_ph = v_ph * i_ph; p_sum = p_ph.sum(axis=0)
rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
v_ab = v_ph[0] - v_ph[1]
Va = a["V_ph"] * np.exp(1j * phi); Vb = Va * np.exp(-2j * math.pi / 3); Vab = Va - Vb
print(f"한 전기 주기 {Te * 1e3:.3f} ms, 상전압 a 실효값 {rms(v_ph[0]):.4f} V, 상전류 a 실효값 {rms(i_ph[0]):.4f} A")
print(f"선간전압 a-b 실효값 {rms(v_ab):.4f} V, |V_a - V_b| / |V_a| = {abs(Vab) / abs(Va):.6f}, "
      f"V_ab가 V_a보다 앞선 각 {math.degrees(np.angle(Vab / Va)):.3f}°")
print(f"세 상 순시 전력의 합: 평균 {p_sum.mean():.2f} W, 최대 {p_sum.max():.2f} W, 최소 {p_sum.min():.2f} W, "
      f"최대 - 최소 {p_sum.max() - p_sum.min():.1e} W")
print(f"상 a 순시 전력: 최대 {p_ph[0].max():.2f} W, 최소 {p_ph[0].min():.3f} W, 평균 {p_ph[0].mean():.2f} W")

print("\n== 연습문제: 인덕턴스 L을 10배(300 µH)로 ==")
c = phase_power(L_scale=10.0)
print(f"리액턴스 {c['X'] * 1e3:.3f} mΩ, 선간전압 {c['V_line']:.4f} V, 역률 {c['pf']:.5f} (φ {c['phi_deg']:.3f}°), "
      f"3상 입력 전력 {c['P_in']:.2f} W")

L = lambda x: [float(v) for v in x]
R = {"conditions": {"motor": "VM-S", "p": p, "k": m["k"], "R": m["R"], "L": m["L"], "n_rpm": tp["n_work"],
                    "T_work": tp["T_work"], "Umax": m["Umax"], "P_work_mech_ref": tp["P_work"]},
     "phasor": a, "no_reactance": b, "L_x10": c,
     "line": {"V_line_minus_U": dV, "V_line_minus_U_percent": dV / a["U"] * 100,
              "no_reactance_V_line_minus_U": b["V_line"] - b["U"]},
     "power": {"P_mech": P_mech, "P_cu": P_cu, "P_mech_plus_cu": P_mech + P_cu, "P_EI": 3 * a["E_ph"] * a["I_ph"],
               "P_in_minus_UI": a["P_in"] - a["UI"], "P_in_minus_no_reactance": a["P_in"] - b["P_in"],
               "S_apparent": S_app},
     "time": {"N": N, "Te_s": Te, "v_a_rms": rms(v_ph[0]), "i_a_rms": rms(i_ph[0]), "v_ab_rms": rms(v_ab),
              "Vab_over_Va": abs(Vab) / abs(Va), "Vab_lead_deg": float(np.degrees(np.angle(Vab / Va))),
              "p_sum_mean": float(p_sum.mean()), "p_sum_max": float(p_sum.max()), "p_sum_min": float(p_sum.min()),
              "p_sum_spread": float(p_sum.max() - p_sum.min()),
              "p_a_max": float(p_ph[0].max()), "p_a_min": float(p_ph[0].min()), "p_a_mean": float(p_ph[0].mean())}}
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, sort_keys=True)
print("\nresults.json 저장")
