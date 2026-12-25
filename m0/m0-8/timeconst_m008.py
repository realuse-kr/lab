"""무부하 모터에 계단 전압을 걸 때 속도 응답의 해석해를 1차 근사(기계 시정수)와 비교한다."""
import math
from scipy.optimize import brentq
import m0_motor as mm

def step_times(name, U):
    """두 시정수, 속도가 최종값의 63.2 %·95 %에 닿는 시각, 전류 최댓값"""
    d = mm.motor(mm.load(), name)
    te, tm = d["tau_e"], d["tau_m"]
    root = math.sqrt(tm * tm - 4 * te * tm)               # tm > 4te이면 실수
    t1, t2 = (tm + root) / 2, (tm - root) / 2             # 느린 시정수, 빠른 시정수
    frac = lambda t: 1 - (t1 * math.exp(-t / t1) - t2 * math.exp(-t / t2)) / (t1 - t2)
    reach = lambda level: brentq(lambda t: frac(t) - level, 0.0, 20 * tm, xtol=1e-15)
    tp = math.log(t1 / t2) * t1 * t2 / (t1 - t2)          # 전류가 가장 큰 시각
    i_peak = U / d["R"] * tm / (t1 - t2) * (math.exp(-tp / t1) - math.exp(-tp / t2))
    return te, tm, t1, t2, reach(1 - math.exp(-1)), reach(0.95), i_peak, d["I_peak"]

def main(U=10.0):
    for name in ("VM-S", "VM-L"):
        te, tm, t1, t2, t63, t95, ip, imax = step_times(name, U)
        print(f"{name}: τe {te * 1e3:.3f} ms, τm {tm * 1e3:.3f} ms, τ1 {t1 * 1e3:.3f} ms, τ2 {t2 * 1e3:.3f} ms")
        print(f"  63.2 %: 해석해 {t63 * 1e3:.3f} ms, 1차 근사 {tm * 1e3:.3f} ms ({100 * (t63 / tm - 1):+.2f} %)")
        print(f"  95 %: 해석해 {t95 * 1e3:.3f} ms, 1차 근사 {tm * math.log(20) * 1e3:.3f} ms")
        print(f"  {U:.0f} V 전류 최댓값 {ip:.1f} A (순시 최대 {imax:.0f} A)")

if __name__ == "__main__":
    main()
