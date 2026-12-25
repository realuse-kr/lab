"""VM-S의 토크 상수(도체의 힘)와 역기전력 상수(도체의 전압)를 따로 계산해 비교한다. m0_motor.py를 쓴다."""
import math
import m0_motor as mm

P = mm.load(); m = P["motors"]["VM-S"]; mg = P["magnet"]
Bg = mm.gap_flux_density(mg["Br20_T"], mg["mu_r"], mg["g_m"], mg["hm_m"])   # 공극 자속밀도 [T]
l, r, N = m["l_stack_m"], m["r_gap_m"], m["N_eff"]

# 토크 쪽: 1 A가 흐르는 도체 하나의 힘 F = Bg*l*I, 토크 r*F, 도체 N개의 합
F1 = Bg * l * 1.0
Kt = N * r * F1                                   # N·m/A
# 전압 쪽: 1 rad/s로 돌 때 도체 속도 v = r*ω, 도체 하나의 전압 e = Bg*l*v, 직렬 N개의 합
e1 = Bg * l * (r * 1.0)
Ke = N * e1                                       # V·s/rad
print(f"Bg = {Bg:.4f} T, 도체 하나: 1 A일 때 힘 {F1:.5f} N, 토크 {r * F1:.6f} N·m, 1 rad/s일 때 전압 {e1:.6f} V")
print(f"Kt = {Kt:.6f} N·m/A, Ke = {Ke:.6f} V·s/rad, 차이 {Kt - Ke:.1e}")

# 가정한 일하는 점에서 전력 확인: 역기전력이 받는 전력 E·I와 기계 출력 T·ω
tp = mm.target_motor_point(P, "S")
T, w = tp["T_work"], mm.rpm_to_rads(tp["n_work"])
I = T / Kt; E = Ke * w
print(f"T = {T:.2f} N·m, n = {tp['n_work']:.0f} rpm (ω = {w:.2f} rad/s) -> I = {I:.2f} A, E = {E:.2f} V")
print(f"E·I = {E * I:.1f} W, T·ω = {T * w:.1f} W")

# 단위 환산: 1000 rpm은 몇 rad/s인가
w_krpm = mm.rpm_to_rads(1000.0)
print(f"1000 rpm = {w_krpm:.3f} rad/s, Ke = {Ke * w_krpm:.2f} V/krpm")
