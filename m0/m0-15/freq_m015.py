"""극쌍수 p와 회전 속도 n(rpm)으로 전기 주파수 f_e = p·n/60과 리액턴스 X = ω_e·L을 계산한다."""
import math
import m0_motor as mm

P = mm.load()
POLE_PAIRS = (1, 2, 4, 8)

def electrical_frequency(p, n_rpm):
    """전기각이 1초에 도는 바퀴 수 [Hz]"""
    return p * n_rpm / 60.0

def operating_points():
    """(이름, 회전 속도 rpm, 상인덕턴스 L, 상저항 R): 일하는 점과 무부하 속도"""
    out = []
    for name, key in (("VM-S", "S"), ("VM-L", "L")):
        m, t = mm.motor(P, name), mm.target_motor_point(P, key)
        out += [(f"{name} 일하는 점", t["n_work"], m["L"], m["R"]),
                (f"{name} 무부하", m["n0_rpm"], m["L"], m["R"])]
    return out

def main():
    for label, n, L, R in operating_points():
        fe = [electrical_frequency(p, n) for p in POLE_PAIRS]
        X = 2 * math.pi * electrical_frequency(4, n) * L      # p = 4일 때 X = ω_e·L
        print(f"{label} {n:.2f} rpm: f_e = " + ", ".join(f"{f:.1f}" for f in fe)
              + f" Hz (p = 1, 2, 4, 8) / p = 4: X = {X * 1e3:.2f} mΩ, X/R = {X / R:.3f}")

if __name__ == "__main__":
    main()
