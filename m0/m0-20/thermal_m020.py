"""1차 열 모델로 권선이 155 °C에 닿는 시각을 수치 적분으로 구한다. m0_motor.py를 쓴다."""
import math
from scipy.integrate import solve_ivp
import m0_motor as mm

P = mm.load()

def heating(t, th, I, m, R_fixed):
    """τ_th·dθ/dt = R_th·I²·R(θ) − (θ − 40). R_fixed가 None이면 R(θ)를 권선 온도로 보정한다"""
    R = mm.R_at(m["R20_ohm"], P, th[0]) if R_fixed is None else R_fixed
    return [(m["Rth_KperW"] * I**2 * R - (th[0] - m["T_amb_C"])) / m["tau_th_s"]]

def time_to_limit(name, I, R_fixed=None, t_end=1.0e5):
    """40 °C에서 전류 I를 계속 흘릴 때 권선이 155 °C에 닿는 시각 [s]. t_end까지 닿지 않으면 inf"""
    m = P["motors"][name]
    hit = lambda t, th, *args: th[0] - m["T_wmax_C"]
    hit.terminal = True
    s = solve_ivp(heating, (0.0, t_end), [m["T_amb_C"]], args=(I, m, R_fixed), events=hit, rtol=1e-10, atol=1e-10)
    return s.t_events[0][0] if s.t_events[0].size else math.inf

if __name__ == "__main__":
    for name, key in (("VM-S", "S"), ("VM-L", "L")):
        I_cont = mm.continuous_current(P, name)["I_cont"]
        T_stall = mm.target_motor_point(P, key)["T_stall"]    # 정지 요구 토크
        for T_mag in (20.0, 100.0):
            k = mm.motor(P, name, T_mag)["k"]
            print(f"{name} 자석 {T_mag:.0f} °C: 연속 토크 {k * I_cont:.2f} N·m (전류 {I_cont:.2f} A)")
            for what, I in (("순시 최대", P["motors"][name]["I_peak_A"]), ("정지 요구", T_stall / k)):
                print(f"  {what} {k * I:6.2f} N·m, 전류 {I:6.2f} A: 155 °C까지 {time_to_limit(name, I):8.1f} s")
