"""M0-12 전체 계산. 감은 수 배율 a = 0.5, 1, 2의 표, 전압 한계와 무부하 속도 요구가 허락하는 a의 범위,
그림용 a 구간(0.25~2.5), 배율 법칙 확인. 결과는 results.json에 쓴다. VM-S 자체 값은 바꾸지 않는다."""
import json
import numpy as np
from winding_m012 import base, work, w, rewind, main

print("## 본문 코드 winding_m012.py의 출력")
main()
print()
print("## 전체 계산 run_m012.py의 출력")

R = {"Umax": base["Umax"], "T_work": work["T_work"], "n_work_rpm": work["n_work"], "w_work": w,
     "n_noload_req_rpm": work["n_noload"], "T_stall_req": work["T_stall"]}
rows = [rewind(a) for a in (0.5, 1.0, 2.0)]
R["rows"] = rows
one = rows[1]
# 배율 법칙 확인: a = 0.5, 2에서 a = 1에 대한 비
R["ratios"] = {str(d["a"]): {q: d[q] / one[q] for q in ("k", "R", "L", "I", "U", "n0_rpm", "Km", "loss", "tau_e")}
               for d in (rows[0], rows[2])}
# 각 조건이 허락하는 a의 상한(U가 a에, 무부하 속도가 1/a에 비례하므로 a = 1 값의 비로 바로 나온다)
R["a_max_voltage"] = base["Umax"] / one["U"]                 # 일하는 점 전압 ≤ 전압 한계
R["a_max_noload"] = one["n0_rpm"] / work["n_noload"]         # 무부하 속도 ≥ 1500 rpm
R["N_eff_at_a_max_noload"] = R["a_max_noload"] * one["N_eff"]
# 상한에서 다시 계산해 경계가 맞는지 확인
R["check_U_at_a_max_voltage"] = rewind(R["a_max_voltage"])["U"]
R["check_n0_at_a_max_noload"] = rewind(R["a_max_noload"])["n0_rpm"]
# 정지 요구 토크 18.72 N·m의 전류(참고)
R["stall_I"] = [work["T_stall"] / d["k"] for d in rows]
# 인버터 한 상에 흐르는 전류: 일하는 점의 상전류 실효값 = I/√3 (I는 상전류 실효값의 √3배)
R["I_phase_rms"] = [d["I"] / np.sqrt(3) for d in rows]
# 그림용 구간
grid = np.round(np.linspace(0.25, 2.5, 91), 6)
R["grid"] = grid.tolist()
R["grid_U"] = [rewind(a)["U"] for a in grid]
R["grid_n0"] = [rewind(a)["n0_rpm"] for a in grid]
R["grid_Km"] = [rewind(a)["Km"] for a in grid]
R["Km_spread"] = float(np.ptp(R["grid_Km"]))
R = json.loads(json.dumps(R, default=float))
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, sort_keys=True)

print(f"전압 한계 U_max = {R['Umax']:.4f} V, 일하는 점 {R['T_work']:.4f} N·m @ {R['n_work_rpm']:.0f} rpm "
      f"({R['w_work']:.4f} rad/s), 무부하 속도 요구 {R['n_noload_req_rpm']:.0f} rpm")
print("a | N_eff | k [N·m/A] | R [Ω] | L [µH] | I [A] | E [V] | U [V] | 한계 안 | 무부하 [rpm] | K_m | 동손 [W] | τ_e [ms]")
for d in rows:
    E = d["k"] * w
    print(f"{d['a']:.1f} | {d['N_eff']:.0f} | {d['k']:.4f} | {d['R']:.4f} | {d['L'] * 1e6:.1f} | {d['I']:.2f} | "
          f"{E:.2f} | {d['U']:.2f} | {d['fits']} | {d['n0_rpm']:.1f} | {d['Km']:.4f} | {d['loss']:.2f} | {d['tau_e'] * 1e3:.3f}")
for a, r in R["ratios"].items():
    print(f"a = {a}의 비(a = 1 기준): " + ", ".join(f"{q} {v:.4f}" for q, v in r.items()))
print(f"일하는 점 전압이 한계 안에 드는 a 상한 {R['a_max_voltage']:.4f} (그 a에서 U = {R['check_U_at_a_max_voltage']:.4f} V)")
print(f"무부하 속도가 요구 이상인 a 상한 {R['a_max_noload']:.4f} (그 a에서 {R['check_n0_at_a_max_noload']:.2f} rpm, "
      f"N_eff {R['N_eff_at_a_max_noload']:.2f})")
print("정지 요구 {:.2f} N·m의 전류: ".format(R["T_stall_req"]) + ", ".join(f"{i:.2f} A" for i in R["stall_I"]))
print(f"a = 0.25~2.5 구간 K_m의 최댓값 − 최솟값 {R['Km_spread']:.3e}")
print("일하는 점 상전류 실효값(I/√3): " + ", ".join(f"{i:.2f} A" for i in R["I_phase_rms"]))
