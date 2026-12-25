"""M0-15 전체 계산. 극쌍수 1·2·4·8과 네 회전 속도의 전기 주파수, 리액턴스, 같은 k에서의 자석 쇄교자속,
자석 자속 파형으로 센 주기 수와 주파수. 실행: python3 run_m015.py > output.txt (results.json도 만든다)."""
import json, math
import numpy as np
import m0_motor as mm
from freq_m015 import P, POLE_PAIRS, electrical_frequency, main, operating_points

print("[본문 코드 freq_m015.py의 출력]")
main()

R = {"pole_pairs": list(POLE_PAIRS), "points": []}
for label, n, L, Rph in operating_points():
    fe = np.array([electrical_frequency(p, n) for p in POLE_PAIRS])
    we = 2 * math.pi * fe                                   # 전기 각속도 [rad/s]
    X = we * L                                              # p = 4가 아닌 값은 L을 그대로 둔 가정
    R["points"].append({"label": label, "n_rpm": n, "omega_mech_radps": mm.rpm_to_rads(n), "L_H": L, "R_ohm": Rph,
                        "fe_Hz": fe.tolist(), "omega_e_radps": we.tolist(), "X_ohm": X.tolist(), "X_over_R": (X / Rph).tolist()})

# 같은 토크 상수 k를 지킬 때 p에 따른 자석 쇄교자속 psi_f = k/(sqrt(1.5)·p)
R["psi_f_same_k"] = {}
for name in ("VM-S", "VM-L"):
    k = mm.motor(P, name)["k"]
    R["psi_f_same_k"][name] = {"k": k, "psi_f_Wb": [k / (math.sqrt(1.5) * p) for p in POLE_PAIRS]}

# 자석 자속 파형 psi_a/psi_f = cos(p·theta): 한 바퀴의 주기 수와, 시간 파형의 상승 영점 간격으로 잰 주파수
theta = np.linspace(0.0, 2 * math.pi, 36000, endpoint=False)
cycles = {}
for p in POLE_PAIRS:
    y = np.cos(p * theta)
    cycles[str(p)] = int(np.sum((np.roll(y, 1) < 0) & (y >= 0)))   # 한 바퀴를 원으로 이어서 센다
t = np.arange(0.0, 1.0, 1e-6)
measured, rel = [], []
for label, n, _, _ in operating_points():
    row = []
    for p in POLE_PAIRS:
        y = np.cos(p * mm.rpm_to_rads(n) * t)
        i = np.nonzero((y[:-1] < 0) & (y[1:] >= 0))[0]
        tz = t[i] - y[i] * (t[i + 1] - t[i]) / (y[i + 1] - y[i])  # 직선 보간한 상승 영점 시각
        f = (len(tz) - 1) / (tz[-1] - tz[0])
        row.append(f); rel.append(abs(f / electrical_frequency(p, n) - 1))
    measured.append({"label": label, "fe_measured_Hz": row})
R["waveform_check"] = {"cycles_per_revolution": cycles, "measured": measured, "max_relative_difference": max(rel),
                       "dt_s": 1e-6, "window_s": 1.0}

# 고정값과 대조할 값
R["ref_check"] = {name: {key: mm.motor(P, name)[key] for key in ("k", "psi_f", "L", "R", "n0_rpm")} for name in ("VM-S", "VM-L")}
R["ref_check"]["target_S_n_work"] = mm.target_motor_point(P, "S")["n_work"]
R["ref_check"]["target_L_n_work"] = mm.target_motor_point(P, "L")["n_work"]

print("\n[전체 계산 run_m015.py]")
for pt in R["points"]:
    print(f"{pt['label']}: n = {pt['n_rpm']:.4f} rpm, ω = {pt['omega_mech_radps']:.3f} rad/s")
    for p, f, w, x, xr in zip(POLE_PAIRS, pt["fe_Hz"], pt["omega_e_radps"], pt["X_ohm"], pt["X_over_R"]):
        print(f"  p = {p}: f_e = {f:.4f} Hz, ω_e = {w:.3f} rad/s, X = {x * 1e3:.4f} mΩ, X/R = {xr:.4f}")
for name, d in R["psi_f_same_k"].items():
    print(f"{name} k = {d['k']:.5f} N·m/A, psi_f (p = 1, 2, 4, 8) = " + ", ".join(f"{v:.5f}" for v in d["psi_f_Wb"]) + " Wb")
print("한 바퀴의 주기 수:", cycles)
print(f"파형으로 잰 주파수와 p·n/60의 최대 상대 차이: {max(rel):.3e}")
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
