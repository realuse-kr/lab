"""VM-S의 토크-속도 직선(전압 한계 U_max)과 순시 최대 전류로 자른 한계. 등가 DC 모델."""
import m0_motor as mm

P = mm.load()
m = mm.motor(P, "VM-S")                      # 자석 20 °C의 k, 상저항 R, 전압 한계 U_max
k, R, U = m["k"], m["R"], m["Umax"]
I_peak = P["motors"]["VM-S"]["I_peak_A"]     # 순시 최대 전류(가정)

w0 = U / k                                   # 무부하 각속도 [rad/s]
I_s = U / R                                  # 직선 위 정지 전류 [A]
T_s = k * U / R                              # 직선 위 정지 토크 [N·m]
T_pk = k * I_peak                            # 순시 최대 전류의 토크 [N·m]
w_c = (U - R * I_peak) / k                   # 직선이 T_pk와 만나는 각속도 [rad/s]

def T_max(n_rpm):
    """n_rpm에서 낼 수 있는 최대 토크: 전압 직선과 전류 한계 가운데 작은 값"""
    w = mm.rpm_to_rads(n_rpm)
    return max(0.0, min(k * (U - k * w) / R, T_pk))

print(f"U_max {U:.2f} V, k {k:.4f} N·m/A, R {R:.3f} Ω")
print(f"무부하 속도 {w0:.1f} rad/s = {mm.rads_to_rpm(w0):.0f} rpm")
print(f"직선 위 정지 토크 {T_s:.1f} N·m (전류 {I_s:.0f} A)")
print(f"전류 한계 {I_peak:.0f} A → {T_pk:.1f} N·m, 꺾이는 점 {mm.rads_to_rpm(w_c):.0f} rpm")
for n in (0, 750, 1500, 1680):
    print(f"{n:4d} rpm: 낼 수 있는 최대 토크 {T_max(n):5.2f} N·m")
