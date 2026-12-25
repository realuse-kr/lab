"""M0-16 전체 계산. 본문 코드(torque_ripple_m016.py)의 출력에 이어 해석식 대조, 동손, 리플 주파수,
전류 실효값을 같게 둔 경우(연습문제)를 계산하고 results.json을 쓴다."""
import json
import numpy as np
import m0_motor as mm
import torque_ripple_m016 as tr

print("[본문 코드 출력]")
tr.report()

P, K, w, j = tr.P, tr.K, tr.w, tr.j
m = mm.motor(P, "VM-S"); p = tr.p; R = m["R"]
deg = j * 0.1
F = lambda x: float(x)
L = lambda a: [round(float(v), 6) for v in a]

Ts, T6 = tr.T["사인파"], tr.T["6-step"]
rms_s = np.sqrt(np.mean(tr.cur["사인파"][0] ** 2))
rms_6 = np.sqrt(np.mean(tr.cur["6-step"][0] ** 2))
conducting = sum((np.abs(i) > 0).astype(int) for i in tr.cur["6-step"])

# 해석식: 한 구간(60°) 안에서 T = √3·K·I_sq·cos(φ), φ는 −30°~30°
mean_6_formula = 3 * np.sqrt(3) / np.pi * K * tr.I_sq
max_6_formula = np.sqrt(3) * K * tr.I_sq
min_6_formula = 1.5 * K * tr.I_sq
ripple_formula = (1 - np.sqrt(3) / 2) * np.pi / 3

n = 750.0
f_e = p * n / 60.0
R_ = {
    "conditions": {"motor": "VM-S", "p": p, "psi_f_Wb": F(m["psi_f"]), "k_NmA": F(m["k"]), "K_phase_Vs_per_rad": F(K),
                   "R20_ohm": R, "L_H": m["L"], "tau_e_s": F(m["tau_e"]), "n_rpm": n, "omega_rad_s": F(w),
                   "T_goal_Nm": F(tr.T_goal), "grid_points_per_electrical_cycle": int(len(j)), "grid_step_deg": 0.1},
    "emf": {"phase_peak_V": F(K * w), "line_rms_V": F(np.sqrt(3) * K * w / np.sqrt(2)), "E_k_omega_V": F(m["k"] * w)},
    "sinusoidal": {"I_peak_A": F(tr.I_m), "I_rms_A": F(rms_s), "T_mean": F(Ts.mean()), "T_min": F(Ts.min()), "T_max": F(Ts.max()),
                   "ripple": F(tr.ripple(Ts)), "T_max_minus_min": F(Ts.max() - Ts.min()),
                   "k_times_sqrt3_Irms": F(m["k"] * np.sqrt(3) * rms_s), "copper_loss_W": F(3 * rms_s ** 2 * R)},
    "six_step": {"I_sq_A": F(tr.I_sq), "I_rms_A": F(rms_6), "I_rms_formula_A": F(tr.I_sq * np.sqrt(2 / 3)),
                 "T_mean": F(T6.mean()), "T_min": F(T6.min()), "T_max": F(T6.max()), "ripple": F(tr.ripple(T6)),
                 "T_mean_formula": F(mean_6_formula), "T_min_formula": F(min_6_formula), "T_max_formula": F(max_6_formula),
                 "ripple_formula": F(ripple_formula), "copper_loss_W": F(3 * rms_6 ** 2 * R),
                 "deg_of_max_first4": L(deg[np.isclose(T6, T6.max(), rtol=0, atol=1e-9)][:4]),
                 "deg_of_min_first4": L(deg[np.isclose(T6, T6.min(), rtol=0, atol=1e-9)][:4]),
                 "conducting_phases_min_max": [int(conducting.min()), int(conducting.max())]},
    "compare": {"rms_ratio_six_over_sin": F(rms_6 / rms_s), "loss_ratio_six_over_sin": F((rms_6 / rms_s) ** 2),
                "pi_over_3": F(np.pi / 3), "ripple_periods_per_electrical_cycle": 6,
                "ripple_periods_per_revolution": 6 * p, "f_e_Hz": F(f_e), "ripple_freq_Hz": F(6 * f_e),
                "sector_time_s": F(1 / (6 * f_e)), "tau_e_over_sector": F(m["tau_e"] * 6 * f_e)},
}
# 연습문제: 상전류 실효값을 사인파와 같은 값으로 두면
I_sq2 = rms_s / np.sqrt(2 / 3)
T6b = tr.torque([tr.six_step(s, I_sq2) for s in tr.SHIFT])
R_["exercise_equal_rms"] = {"I_sq_A": F(I_sq2), "T_mean": F(T6b.mean()), "T_min": F(T6b.min()), "T_max": F(T6b.max()),
                            "ripple": F(tr.ripple(T6b)), "T_mean_over_sin": F(T6b.mean() / Ts.mean())}
# 본문 MATLAB 네 줄과 같은 계산(반올림한 K와 Isq, 양 끝점을 포함한 601점)
th = np.linspace(30, 90, 601) * np.pi / 180
T_m = np.sqrt(3) * (4 * 0.049233) * 50.587 * np.cos(th - np.pi / 3)
R_["matlab_equivalent"] = {"ripple": F((T_m.max() - T_m.min()) / T_m.mean()), "T_mean": F(T_m.mean())}
# 그림용 파형(1° 간격)
k1 = j % 10 == 0
R_["wave_1deg"] = {"deg": L(deg[k1]), "T_sin": L(Ts[k1]), "T_six": L(T6[k1]), "ia_sin": L(tr.cur["사인파"][0][k1]),
                   "six_abc": [L(i[k1]) for i in tr.cur["6-step"]], "emf_abc_V": [L(K * w * tr.unit(s)[k1]) for s in tr.SHIFT]}

S, X, C = R_["sinusoidal"], R_["six_step"], R_["compare"]
print("\n[조건]")
print(f"VM-S p = {p}, ψf = {m['psi_f']:.5f} Wb, K = p·ψf = {K:.5f} V·s/rad, k = {m['k']:.5f} N·m/A, 750 rpm = {w:.4f} rad/s")
print(f"상 역기전력 최댓값 {K * w:.3f} V, 선간전압 실효값으로 {R_['emf']['line_rms_V']:.3f} V (k·ω = {m['k'] * w:.3f} V)")
print("\n[사인파]")
print(f"상전류 최댓값 {tr.I_m:.3f} A, 실효값 {rms_s:.3f} A, k·√3·실효값 = {S['k_times_sqrt3_Irms']:.4f} N·m")
print(f"최대 − 최소 = {S['T_max_minus_min']:.2e} N·m, 동손 3·I²·R = {S['copper_loss_W']:.2f} W")
print("\n[6-step]")
print(f"사각 전류 {tr.I_sq:.3f} A, 실효값 {rms_6:.3f} A (식 {X['I_rms_formula_A']:.3f}), 통전 상 수 {X['conducting_phases_min_max']}")
print(f"평균 {X['T_mean']:.4f} (식 {mean_6_formula:.4f}), 최대 {X['T_max']:.4f} (식 {max_6_formula:.4f}), "
      f"최소 {X['T_min']:.4f} (식 {min_6_formula:.4f}) N·m")
print(f"리플 {100 * X['ripple']:.3f} % (식 {100 * ripple_formula:.3f} %), 최대인 전기각 {X['deg_of_max_first4']}, "
      f"최소인 전기각 {X['deg_of_min_first4']}")
print(f"동손 {X['copper_loss_W']:.2f} W")
print("\n[비교]")
print(f"실효값 비 {C['rms_ratio_six_over_sin']:.4f} (π/3 = {np.pi / 3:.4f}), 동손 비 {C['loss_ratio_six_over_sin']:.4f}")
print(f"리플 주기: 전기 한 주기에 6번, 한 회전에 {6 * p}번, 750 rpm에서 f_e = {f_e:.1f} Hz, 리플 {6 * f_e:.1f} Hz")
print(f"한 구간 {1e3 * C['sector_time_s']:.3f} ms, τe/구간 = {C['tau_e_over_sector']:.3f}")
E = R_["exercise_equal_rms"]
print("\n[연습: 상전류 실효값을 같게]")
print(f"사각 전류 {I_sq2:.3f} A, 평균 {E['T_mean']:.3f} N·m (사인파의 {E['T_mean_over_sin']:.4f}배), "
      f"최소 {E['T_min']:.3f}, 최대 {E['T_max']:.3f}, 리플 {100 * E['ripple']:.3f} %")

print(f"\n[MATLAB 네 줄과 같은 계산] 리플 {R_['matlab_equivalent']['ripple']:.5f}")

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R_, f, ensure_ascii=False, indent=1)
