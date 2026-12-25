"""가상 2상 하이브리드 스텝모터를 한 상씩 켜는 풀스텝으로 돌리고 탈조 여부를 판정한다."""
import math
from m0_motor import load

S = load()["stepper"]
K = S["T_hold_Nm"] / S["I_rated_A"]                     # 토크 계수 0.5 N·m/A
NR, R, LH, VDC, I0 = S["rotor_teeth"], S["R_ohm"], S["L_H"], S["V_supply"], S["I_rated_A"]
JT, B = S["J_rotor_kgm2"] + S["J_load_kgm2"], S["b_Nms"]  # 회전자 + 부하 관성, 점성 마찰
STEP = 2 * math.pi / S["steps_per_rev"]                 # 1스텝 = 1.8° [rad]
ORDER = ((I0, 0.0), (0.0, I0), (-I0, 0.0), (0.0, -I0))  # 지령 번호 % 4 → (A상, B상) 전류 지령

def coil(i, ref, e, h):
    """±24 V로 전류를 지령 쪽으로 몰고 4 A에서 자른다. 지령이 0이면 반대 전압으로 0까지 줄인다."""
    if ref:
        s = math.copysign(1.0, ref)
        return s * min(s * (i + (s * VDC - R * i - e) / LH * h), I0)
    if i:
        n = i + (-math.copysign(VDC, i) - R * i - e) / LH * h
        return 0.0 if n * i <= 0 else n                  # 0을 지나면 끊는다
    return (math.copysign(VDC, e) - e) / LH * h if abs(e) > VDC else 0.0

def simulate(rate, load_Nm, n_steps=200, dt=1e-6, hold=0.02, stop=False):
    """부하를 받친 채 정지한 상태에서 rate [스텝/s]로 n_steps번 지령한다. 위치 차이의 단위는 스텝."""
    th, w, iA, iB = -math.asin(load_Nm / (K * I0)) / NR, 0.0, I0, 0.0
    diffs = []
    for k in range(1, n_steps + 2):                     # 마지막 구간은 지령을 멈추고 hold초 유지
        rA, rB = ORDER[min(k, n_steps) % 4]
        span = 1.0 / rate if k <= n_steps else hold
        n = int(span / dt + 1e-9)
        for h in [dt] * n + ([span - n * dt] if span - n * dt > 1e-12 else []):
            s, c = math.sin(NR * th), math.cos(NR * th)
            iA, iB = coil(iA, rA, -K * s * w, h), coil(iB, rB, K * c * w, h)
            w += (-K * iA * s + K * iB * c - B * w - load_Nm) / JT * h
            th += w * h
        diffs.append((min(k, n_steps) * STEP - th) / STEP)  # 다음 지령 직전의 (지령 − 실제)
        if stop and diffs[-1] > 1.0:
            break
    lost = [j for j, d in enumerate(diffs[:n_steps], 1) if d > 1.0]   # 1스텝 넘게 뒤처진 지령 번호
    return {"lost": bool(lost), "first_step": lost[0] if lost else None, "diffs": diffs}
