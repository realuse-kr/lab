"""대형 L 일하는 점의 직선 파워와 축 파워, 같은 축 파워에서 모터 속도별 토크. P = T·ω, ω = 2πn/60."""
import math
import m0_motor as mm

def rpm_to_rads(n):
    return 2 * math.pi * n / 60              # 1회전은 2π rad, 1분은 60 s

P = mm.load()
t = P["targets"]["L"]                        # 대형 L 목표(일하는 점, 리드, 감속비, 효율은 가정)
n_work = t["work_v_mps"] / t["lead_m"] * t["ratio"] * 60      # 모터 속도 [rpm]
P_load = t["work_N"] * t["work_v_mps"]                        # 직선 쪽 P = F·v [W]
P_shaft = P_load / (t["eta_screw"] * t["eta_gear"])           # 축 쪽 파워 [W]
T_work = P_shaft / rpm_to_rads(n_work)                        # T = P/ω [N·m]

if __name__ == "__main__":
    print(f"직선 쪽 F·v = {t['work_N']:.0f} N × {t['work_v_mps']:.3f} m/s = {P_load:.0f} W")
    print(f"축 쪽 T·ω = {T_work:.3f} N·m × {rpm_to_rads(n_work):.3f} rad/s = {P_shaft:.1f} W")
    print(f"축 쪽 - 직선 쪽 = {P_shaft - P_load:.1f} W")
    print("n [rpm]   ω [rad/s]   T = P/ω [N·m]")
    for n in (1200, 2400, 4800, 9600):
        w = rpm_to_rads(n)
        print(f"{n:7d} {w:11.3f} {P_shaft / w:15.3f}")
    print(f"rpm을 그대로 넣으면 P/n = {P_shaft / n_work:.3f} (단위가 맞지 않는 값)")
