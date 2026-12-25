"""사인파 역기전력 VM-S(가정)에 사인파 전류와 6-step 전류를 넣고 순간 토크와 리플 비율을 구한다."""
import numpy as np
import m0_motor as mm
P = mm.load(); p = P["motors"]["VM-S"]["p"]
K = p * mm.motor(P, "VM-S")["psi_f"]               # 상 역기전력 최댓값 ÷ ω [V·s/rad]
w = mm.rpm_to_rads(750.0)                          # 기계 각속도 ω [rad/s]
T_goal = mm.target_motor_point(P, "S")["T_work"]   # 같게 맞출 평균 토크 [N·m]
j = np.arange(3600)                                # 전기각 θe = j × 0.1°
SHIFT = (0, 1200, -1200)                           # 상 a, b, c가 늦는 전기각 (0°, 120°, −120°)
unit = lambda s: np.sin(np.radians((j - s) * 0.1))
def six_step(s, I):                                # 120° 통전 사각 전류 [A]
    a = (j - s) % 3600
    return I * (((a >= 300) & (a < 1500)) * 1.0 - ((a >= 2100) & (a < 3300)))
def torque(currents):                              # T = (ea·ia + eb·ib + ec·ic) / ω
    return sum(K * w * unit(s) * i for s, i in zip(SHIFT, currents)) / w
ripple = lambda T: (T.max() - T.min()) / T.mean()  # (최댓값 − 최솟값) ÷ 평균
I_m = T_goal / (1.5 * K)                           # 사인파 상전류 최댓값
I_sq = T_goal * np.pi / (3 * np.sqrt(3) * K)       # 6-step 사각 전류 크기
cur = {"사인파": [I_m * unit(s) for s in SHIFT], "6-step": [six_step(s, I_sq) for s in SHIFT]}
T = {name: torque(c) for name, c in cur.items()}
def report():
    for name in cur:
        rms = np.sqrt(np.mean(cur[name][0] ** 2))  # 상 a 전류의 실효값
        print(f"{name}: 평균 {T[name].mean():.3f} N·m, 최소 {T[name].min():.3f}, 최대 {T[name].max():.3f}, "
              f"리플 {100 * ripple(T[name]):.2f} %, 상전류 실효값 {rms:.2f} A")
if __name__ == "__main__":
    report()
