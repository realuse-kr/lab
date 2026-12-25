"""가상 모터 VM-S·VM-L의 데이터시트 값으로 요구 세 점이 연속 영역 안인지 판정한다. m0_motor.py를 쓴다."""
import math
import m0_motor as mm
P = mm.load()

def seconds_to_limit(m, I, theta0):
    """1차 열 모델(구리 저항 온도 보정). 권선이 최고 온도에 닿는 시간[s]. 닿지 않으면 None"""
    a, P20, Rth = P["copper"]["alpha_R_per_K"], I**2 * m["R20_ohm"], m["Rth_KperW"]
    c = 1 - P20 * Rth * a
    th_ss = (P20 * Rth * (1 - 20 * a) + m["T_amb_C"]) / c        # c > 0일 때 정상상태 권선 온도
    if c > 0 and th_ss <= m["T_wmax_C"]: return None
    return -m["tau_th_s"] / c * math.log((th_ss - m["T_wmax_C"]) / (th_ss - theta0))

def main():
    for name, key in (("VM-S", "S"), ("VM-L", "L")):
        m, t = P["motors"][name], mm.target_motor_point(P, key)
        I_c = mm.continuous_current(P, name)["I_cont"]
        for T_mag in (20.0, 100.0):
            d = mm.motor(P, name, T_mag); k, R, U = d["k"], d["R"], d["Umax"]
            print(f"{name} 자석 {T_mag:.0f} °C: 연속 {k * I_c:.2f} N·m, 순시 {k * m['I_peak_A']:.2f} N·m")
            for label, T, n in (("일하는 점", t["T_work"], t["n_work"]), ("정지 요구", t["T_stall"], 0.0),
                                ("무부하 요구", 0.0, t["n_noload"])):
                I = (T + m["T0_Nm"]) / k                            # 등가 DC 모델 전류, T0를 더한다
                Uneed = R * I + k * mm.rpm_to_rads(n)               # 상저항은 20 °C 값
                s = "안" if I <= I_c and Uneed <= U else f"밖, 155 °C까지 {seconds_to_limit(m, I, m['T_amb_C']):.0f} s"
                print(f"  {label} {T:.2f} N·m @ {n:.0f} rpm: {I:.2f} A (상전류 실효값 {I / math.sqrt(3):.2f} A), "
                      f"전압 {Uneed:.2f}/{U:.2f} V, 연속 영역 {s}")
if __name__ == "__main__":
    main()
