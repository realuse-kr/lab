"""공극 길이별 공극 자속밀도를 자기회로로 계산한다(M0-4). 철심 자기저항·누설 0, 자석 선형 구간."""
import math
import m0_motor as mm

P = mm.load()
MU0, mg, vm = P["mu0"], P["magnet"], P["motors"]["VM-S"]
Br, mur, hm = mg["Br20_T"], mg["mu_r"], mg["hm_m"]
area = 2 * math.pi * vm["r_gap_m"] * vm["l_stack_m"] / (2 * vm["p"])   # VM-S 한 극의 면적 [m²]
mmf = Br * hm / (MU0 * mur)                                            # 자석의 기자력 [A]
rel_magnet = hm / (MU0 * mur * area)                                   # 자석의 자기저항 [A/Wb]

def gap_flux(g):
    """공극 g [m]에서 한 극의 자속 [Wb]과 공극 자속밀도 [T]"""
    rel_gap = g / (MU0 * area)                                         # 공극의 자기저항 [A/Wb]
    flux = mmf / (rel_magnet + rel_gap)                                # 직렬 자기회로
    return flux, flux / area

def main():
    print(f"기자력 {mmf:.1f} A, 한 극 면적 {area * 1e6:.1f} mm², 자석의 자기저항 {rel_magnet:.4e} A/Wb")
    ref = gap_flux(1.0e-3)[1]
    for g_mm in (0.5, 1.0, 1.5, 2.0, 3.0):
        flux, Bg = gap_flux(g_mm * 1e-3)
        closed = mm.gap_flux_density(Br, mur, g_mm * 1e-3, hm)         # Br/(1 + mur*g/hm)
        print(f"g = {g_mm:.1f} mm: 자속 {flux * 1e3:.4f} mWb, Bg = {Bg:.4f} T, "
              f"1 mm 대비 {100 * (Bg / ref - 1):+.1f} %, 닫힌 식과 차이 {abs(Bg - closed):.0e} T")

if __name__ == "__main__":
    main()
