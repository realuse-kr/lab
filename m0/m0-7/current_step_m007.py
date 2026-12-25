"""회전자를 멈춘 모터에 계단 전압 U를 걸 때의 전류(M0-7). 등가 DC 모델, 역기전력 0.
U = R*i + L*di/dt를 해석해와 Forward Euler(고정 시간 스텝 h)로 풀어 비교한다."""
import math
import numpy as np
import m0_motor as mm

P = mm.load()
U, H, T_END = 6.0, 10e-6, 5e-3                    # 계단 전압 [V], 시간 스텝 크기 [s], 계산 구간 [s]

def step_current(R, L):
    """시각 t(0~T_END, 간격 H)에서 해석해와 Forward Euler의 전류 [A]"""
    t = np.arange(round(T_END / H) + 1) * H
    exact = U / R * (1.0 - np.exp(-t * R / L))    # i(t) = (U/R)(1 - e^(-t/tau_e))
    euler = np.zeros_like(t)
    for j in range(len(t) - 1):                   # 현재 기울기로 다음 값을 계산한다
        euler[j + 1] = euler[j] + H * (U - R * euler[j]) / L
    return t, exact, euler

def main():
    for name in ("VM-S", "VM-L"):
        m = mm.motor(P, name)
        R, L, tau = m["R"], m["L"], m["tau_e"]
        t, exact, euler = step_current(R, L)
        i_tau = U / R * (1.0 - math.exp(-1.0))
        print(f"{name}: 최종 전류 {U / R:.1f} A, tau_e {tau * 1e3:.3f} ms, 처음 기울기 {U / L / 1e6:.2f} A/µs, "
              f"i(tau_e) {i_tau:.2f} A, 95 % 시각 {tau * math.log(20) * 1e3:.3f} ms, "
              f"Euler 최대 차이 {np.max(np.abs(euler - exact)):.3f} A")

if __name__ == "__main__":
    main()
