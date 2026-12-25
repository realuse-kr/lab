"""영구자석의 동작점: 리코일 직선과 부하선의 교점. m0_params.json, m0_motor.py를 쓴다."""
import m0_motor as mm

P = mm.load()
MU0, MG = P["mu0"], P["magnet"]
TEMPS = (20, 60, 100, 150)                       # 자석 온도 [°C]
GAPS = (0.5e-3, 1.0e-3, 1.5e-3, 2.0e-3, 3.0e-3)  # 공극 g [m]

def operating_point(Br, g):
    """리코일 직선 B = Br + mu0*mu_r*H 와 부하선 B = -mu0*(hm/g)*H 의 교점 (Bm, Hm)"""
    Hm = -Br / (MU0 * (MG["mu_r"] + MG["hm_m"] / g))
    return Br + MU0 * MG["mu_r"] * Hm, Hm

def main():
    Br = {tc: mm.Br_at(P, tc) for tc in TEMPS}   # 자석 온도별 잔류 자속밀도
    print(f"{'자석 온도':7s}" + "".join(f"{tc:>10d} °C" for tc in TEMPS))
    print(f"{'Br':11s}" + "".join(f"{Br[tc]:11.4f} T" for tc in TEMPS))
    for i, name in enumerate(("Bm", "Hm")):
        for g in GAPS:
            v = [operating_point(Br[tc], g)[i] for tc in TEMPS]
            row = "".join(f"{x:11.4f} T" if i == 0 else f"{x / 1e3:8.1f} kA/m" for x in v)
            print(f"{name} g {g * 1e3:.1f} mm{row}")
    for name in ("VM-S", "VM-L"):
        k20, k100 = (mm.motor(P, name, tc)["k"] for tc in (20.0, 100.0))
        print(f"{name}: k 20 °C {k20:.4f}, 100 °C {k100:.4f} N·m/A, 비 {k100 / k20:.4f}")

if __name__ == "__main__":
    main()
