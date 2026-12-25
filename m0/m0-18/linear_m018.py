"""보이스코일과 선형 모터의 최대 힘, 가속도, 동손, 속도 한계. 20 kN 직접 구동과 VM-S + 스크류의 동손 비교."""
import m0_motor as mm

P = mm.load()                                     # m0_params.json (모든 값은 가정)
F_TARGET = P["targets"]["S"]["stall_N"]           # 소형 S 목표: 멈춘 채 내는 힘 20000 N

def device(d):
    """F = Kf*I, a = F/m, 동손 I^2*R, U = R*I + Kf*v를 v로 푼 속도 한계"""
    Kf, R, I, U = d["Kf_NperA"], d["R_ohm"], d["I_max_A"], d["V_supply"]
    F = Kf * I
    return dict(F=F, a=F / d["m_kg"], loss=I**2 * R, v_Imax=(U - R * I) / Kf, v_I0=U / Kf)

def direct(d, F):
    """같은 Kf와 R로 힘 F를 직접 구동할 때 전류와 동손"""
    I = F / d["Kf_NperA"]
    return I, I**2 * d["R_ohm"]

if __name__ == "__main__":
    for key, name in (("voice_coil", "보이스코일"), ("linear_motor", "선형 모터")):
        r = device(P[key])
        print(f"{name}: 최대 힘 {r['F']:.0f} N, 가속도 {r['a']:.0f} m/s², 동손 {r['loss']:.0f} W, "
              f"속도 한계 {r['v_Imax']:.2f} m/s(최대 전류), {r['v_I0']:.2f} m/s(전류 0)")
    I_lm, loss_lm = direct(P["linear_motor"], F_TARGET)
    T = mm.target_motor_point(P, "S")["T_stall"]    # 리드 5 mm, 효율 0.85로 바꾼 모터 토크
    m = mm.motor(P, "VM-S")
    I_s = T / m["k"]
    loss_s = I_s**2 * m["R"]
    print(f"20 kN, 선형 모터 직접: 전류 {I_lm:.0f} A, 동손 {loss_lm:.0f} W")
    print(f"20 kN, VM-S + 스크류: 토크 {T:.2f} N·m, 전류 {I_s:.2f} A, 동손 {loss_s:.1f} W")
    print(f"동손 비 {loss_lm / loss_s:.0f}배")
