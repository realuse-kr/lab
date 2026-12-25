"""VM-S 도체 76개가 받는 힘을 벡터곱으로 하나씩 계산해 토크로 더하고, 일하는 점 전류를 구한다."""
import numpy as np
import m0_motor as mm

P = mm.load()
m = P["motors"]["VM-S"]
Bg = mm.motor(P, "VM-S")["Bg"]                       # 공극 자속밀도 [T], 가정 값
l, r, N = m["l_stack_m"], m["r_gap_m"], m["N_eff"]   # 적층 길이 [m], 공극 반지름 [m], 유효 도체 수


def conductor_forces(I):
    """공극 둘레에 같은 간격으로 둔 도체 N개의 위치 벡터 [m]와 힘 벡터 [N]. 도체마다 전류 I [A]"""
    th = 2 * np.pi * (np.arange(N) + 0.5) / N                    # 도체의 각도
    s = np.sign(np.cos(m["p"] * th))                             # +1: N극 아래(바깥 방향 자기장)
    out = np.column_stack([np.cos(th), np.sin(th), np.zeros(N)])  # 반지름 방향 단위 벡터
    B = Bg * s[:, None] * out                                    # 자기장 벡터 [T]
    Il = (I * l * s)[:, None] * np.array([0.0, 0.0, 1.0])        # 전류 방향을 자극에 맞춘 I·l 벡터 [A·m]
    return r * out, np.cross(Il, B)                              # 힘 = (I·l) × B


if __name__ == "__main__":
    pos, F = conductor_forces(1.0)
    T_sum = np.cross(pos, F)[:, 2].sum()                         # 축 방향(z) 토크의 합
    k = N * Bg * l * r
    T_work = mm.target_motor_point(P, "S")["T_work"]
    print(f"B_g = {Bg:.4f} T, l = {l:.3f} m, r = {r:.3f} m, N_eff = {N}")
    print(f"도체 하나, 1 A: 힘 {Bg * l:.5f} N, 토크 {Bg * l * r:.6f} N·m")
    print(f"도체 {N}개 벡터 합, 1 A: 토크 {T_sum:.5f} N·m")
    print(f"k = N_eff·B_g·l·r = {k:.5f} N·m/A")
    print(f"일하는 점 {T_work:.3f} N·m → 전류 {T_work / k:.2f} A")
