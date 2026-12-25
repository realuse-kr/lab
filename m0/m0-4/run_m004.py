"""M0-4 전체 계산. 공극별 공극 자속밀도(닫힌 식, 자기회로, 근 찾기 세 방식), 기자력의 몫, 같은 k를 지키는 N_eff.
가정: 철심 자기저항 0, 누설 자속 0, 자석 면적 = 공극 면적, 자석 선형 구간, 자석 20 °C. 결과는 results.json."""
import json
import math
from scipy.optimize import brentq
import m0_motor as mm
import gap_flux_m004 as gf

gf.main()
P = mm.load()
MU0, Br, mur, hm = gf.MU0, gf.Br, gf.mur, gf.hm
GAPS_MM = (0.5, 1.0, 1.5, 2.0, 3.0)
G_REF = 1.0e-3                                      # 가상 모터의 공극(기준)
motors = {n: P["motors"][n] for n in ("VM-S", "VM-L")}
k_ref = {n: mm.motor(P, n)["k"] for n in motors}


def bg_field(g):
    """근 찾기로 푼 공극 자속밀도: 자석 안 자계 x 두께 + 공극 자계 x 길이 = 0, 자석 B = Br + mu0*mur*H, 공극 B = mu0*H"""
    loop = lambda B: (B - Br) / (MU0 * mur) * hm + B / MU0 * g
    return brentq(loop, 0.0, Br, xtol=1e-15, rtol=1e-15)


R = {"assumptions": "철심 자기저항 0, 누설 자속 0, 자석 면적 = 공극 면적, 자석 선형 구간, 자석 20 °C(Br 1.20 T)",
     "Br_T": Br, "mu_r": mur, "hm_m": hm, "mu0": MU0, "mmf_A": gf.mmf, "air_equivalent_of_magnet_mm": hm / mur * 1e3,
     "VM-S_pole_area_m2": gf.area, "VM-S_rel_magnet_A_per_Wb": gf.rel_magnet, "k_ref": k_ref,
     "N_eff_ref": {n: motors[n]["N_eff"] for n in motors}}
Bref = mm.gap_flux_density(Br, mur, G_REF, hm)
rows = []
for g_mm in GAPS_MM:
    g = g_mm * 1e-3
    flux, Bg_circuit = gf.gap_flux(g)
    Bg = mm.gap_flux_density(Br, mur, g, hm)         # 닫힌 식 Br/(1 + mur*g/hm). 기준값과 같은 식
    ratio = Bref / Bg                               # k = N_eff*Bg*l*r를 지키려면 N_eff에 곱할 배율
    row = {"g_mm": g_mm, "flux_VM-S_Wb": flux, "Bg_T": Bg, "Bg_circuit_T": Bg_circuit,
           "Bg_root_T": bg_field(g), "change_vs_1mm_percent": 100 * (Bg / Bref - 1),
           "rel_gap_over_rel_magnet": mur * g / hm, "total_over_rel_magnet": 1 + mur * g / hm,
           "rel_gap_VM-S_A_per_Wb": g / (MU0 * gf.area), "mmf_gap_A": Bg * g / MU0, "mmf_gap_share_percent": 100 * (Bg * g / MU0) / gf.mmf,
           "N_eff_ratio": ratio, "hm_same_Bg_mm": mur * g * Bref / (Br - Bref) * 1e3,
           "Bg_two_magnets_two_gaps_T": mm.gap_flux_density(Br, mur, 2 * g, 2 * hm)}
    for n, m in motors.items():
        need = m["N_eff"] * ratio
        n_int = math.ceil(need - 1e-9)
        row[n] = {"k_same_N_eff": m["N_eff"] * Bg * m["l_stack_m"] * m["r_gap_m"], "N_eff_needed": need,
                  "N_eff_int": n_int, "k_with_N_eff_int": n_int * Bg * m["l_stack_m"] * m["r_gap_m"]}
    rows.append(row)
R["gaps"] = rows
R["max_abs_diff_circuit_T"] = max(abs(r["Bg_T"] - r["Bg_circuit_T"]) for r in rows)
R["max_abs_diff_root_T"] = max(abs(r["Bg_T"] - r["Bg_root_T"]) for r in rows)
R["max_abs_diff_two_magnets_T"] = max(abs(r["Bg_T"] - r["Bg_two_magnets_two_gaps_T"]) for r in rows)
L = motors["VM-L"]
area_L = 2 * math.pi * L["r_gap_m"] * L["l_stack_m"] / (2 * L["p"])
R["VM-L_pole_area_m2"] = area_L
R["VM-L_flux_Wb"] = {f"{r['g_mm']:.1f}mm": r["Bg_T"] * area_L for r in rows}
# 연습문제: 자석을 6 mm로 두껍게 하고 공극 2 mm
hm6, g2 = 6.0e-3, 2.0e-3
Bx = mm.gap_flux_density(Br, mur, g2, hm6)
R["exercise"] = {"hm_mm": 6.0, "g_mm": 2.0, "Bg_T": Bx, "change_vs_ref_percent": 100 * (Bx / Bref - 1), "N_eff_ratio": Bref / Bx,
                 "VM-S_N_eff_needed": motors["VM-S"]["N_eff"] * Bref / Bx}
R["curve"] = {"g_mm": [round(0.05 * i, 2) for i in range(71)],
              "Bg_T": [mm.gap_flux_density(Br, mur, 0.05e-3 * i, hm) for i in range(71)]}

print("가정:", R["assumptions"])
print(f"자석 두께 / mu_r = {R['air_equivalent_of_magnet_mm']:.3f} mm, 기자력 {gf.mmf:.2f} A")
for r in rows:
    s, l = r["VM-S"], r["VM-L"]
    print(f"g {r['g_mm']:.1f} mm  Bg {r['Bg_T']:.6f} T  자기회로 {r['Bg_circuit_T']:.6f}  근 찾기 {r['Bg_root_T']:.6f}  "
          f"변화 {r['change_vs_1mm_percent']:+.2f} %  공극 몫 {r['mmf_gap_share_percent']:.2f} % ({r['mmf_gap_A']:.1f} A)  "
          f"N_eff 배율 {r['N_eff_ratio']:.5f}  같은 Bg의 자석 두께 {r['hm_same_Bg_mm']:.3f} mm")
    print(f"    VM-S: N_eff 그대로 k {s['k_same_N_eff']:.4f}, 필요 N_eff {s['N_eff_needed']:.2f} -> {s['N_eff_int']} (k {s['k_with_N_eff_int']:.4f})"
          f" | VM-L: k {l['k_same_N_eff']:.4f}, 필요 N_eff {l['N_eff_needed']:.2f} -> {l['N_eff_int']} (k {l['k_with_N_eff_int']:.4f})")
print(f"자기회로와 최대 차이 {R['max_abs_diff_circuit_T']:.1e} T, 근 찾기와 최대 차이 {R['max_abs_diff_root_T']:.1e} T, "
      f"자석 두 개·공극 두 개와 최대 차이 {R['max_abs_diff_two_magnets_T']:.1e} T")
print(f"VM-L 한 극 면적 {area_L * 1e6:.1f} mm², 자속", {k: round(v * 1e3, 4) for k, v in R["VM-L_flux_Wb"].items()}, "mWb")
print("연습문제(자석 6 mm, 공극 2 mm):", {k: round(v, 5) for k, v in R["exercise"].items()})
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
