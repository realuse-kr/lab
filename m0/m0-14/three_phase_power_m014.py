"""VM-S 일하는 점(750 rpm, 16.48 N·m)에서 상 페이저로 3상 입력 전력을 계산한다. m0_motor.py를 쓴다."""
import math
import m0_motor as mm

def phase_power(n_rpm=750.0, with_reactance=True, L_scale=1.0):
    P = mm.load(); m = mm.motor(P, "VM-S"); p = P["motors"]["VM-S"]["p"]
    T = mm.target_motor_point(P, "S")["T_work"]           # 일하는 점 토크 16.48 N·m
    w = mm.rpm_to_rads(n_rpm); we = p * w                  # 기계·전기 각속도 [rad/s]
    I_ph = T / m["k"] / math.sqrt(3)                       # 상전류 실효값, 역기전력과 같은 위상
    E_ph = m["k"] * w / math.sqrt(3)                       # 상 역기전력 실효값
    X = we * m["L"] * L_scale if with_reactance else 0.0   # 리액턴스 ω_e·L [Ω]
    V_ph = complex(E_ph + m["R"] * I_ph, X * I_ph)         # 상전압 페이저(상전류가 0° 기준)
    phi = math.atan2(V_ph.imag, V_ph.real)                 # 상전압이 상전류보다 앞선 각
    I, U = T / m["k"], m["R"] * T / m["k"] + m["k"] * w    # 등가 DC 모델
    return dict(T=T, w=w, we=we, I_ph=I_ph, E_ph=E_ph, RI=m["R"] * I_ph, X=X, XI=X * I_ph,
                V_ph=abs(V_ph), V_line=math.sqrt(3) * abs(V_ph), phi_deg=math.degrees(phi),
                pf=math.cos(phi), P_in=3 * abs(V_ph) * I_ph * math.cos(phi), I=I, U=U, UI=U * I)

def report():
    a, b = phase_power(), phase_power(with_reactance=False)
    print(f"상전류 {a['I_ph']:.2f} A, 상 역기전력 {a['E_ph']:.3f} V, 리액턴스 {a['X'] * 1e3:.3f} mΩ")
    print(f"상전압 {a['V_ph']:.4f} V, 선간전압 {a['V_line']:.4f} V, 역률 {a['pf']:.5f} (φ {a['phi_deg']:.3f}°)")
    print(f"3상 입력 전력 {a['P_in']:.2f} W, 등가 DC 모델 {a['U']:.4f} V × {a['I']:.3f} A = {a['UI']:.2f} W")
    print(f"리액턴스 0일 때: 선간전압 {b['V_line']:.4f} V, 역률 {b['pf']:.5f}, 3상 입력 전력 {b['P_in']:.2f} W")
    return a, b

if __name__ == "__main__":
    report()
