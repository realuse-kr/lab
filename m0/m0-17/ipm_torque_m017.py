"""IPM 변형의 토크를 전류각 0~90°에서 계산하고 자석 토크와 릴럭턴스 토크로 나눈다. m0_motor.py를 쓴다."""
import numpy as np
import m0_motor as mm

prm = mm.load()
V, VM = prm["ipm_variant"], mm.motor(prm, "VM-L")
p = prm["motors"]["VM-L"]["p"]
psi_spm, L_spm = VM["psi_f"], VM["L"]                # 표면 부착형 VM-L: L_d = L_q = L
psi_f = V["psi_f_scale"] * psi_spm                   # IPM 변형: 0.85배(가정)
Ld, Lq, Ipk = V["Ld_H"], V["Lq_H"], V["I_amp_A"]    # Ipk는 상전류 최댓값

def torque(beta_deg, psi, ld, lq, amp=Ipk):
    """전류각 beta(q축에서 −d축 쪽으로 잰 각)의 자석 토크와 릴럭턴스 토크"""
    b = np.radians(beta_deg)
    i_d, i_q = -amp * np.sin(b), amp * np.cos(b)
    return 1.5 * p * psi * i_q, 1.5 * p * (ld - lq) * i_d * i_q

def main():
    beta = np.arange(0, 90.001, 0.01)                # 0.01° 간격
    mag, rel = torque(beta, psi_f, Ld, Lq)
    j = np.argmax(mag + rel)
    spm = sum(torque(0.0, psi_spm, L_spm, L_spm))    # L_d = L_q이면 0°에서 최대
    print(f"상전류 최댓값 {Ipk:.0f} A, psi_f {psi_f:.5f} Wb, L_d {Ld*1e6:.0f} µH, L_q {Lq*1e6:.0f} µH")
    print(f"전류각 0도: {mag[0] + rel[0]:.2f} N·m (자석 토크만)")
    print(f"최대 토크 {mag[j] + rel[j]:.2f} N·m, 전류각 {beta[j]:.2f}도")
    print(f"  자석 토크 {mag[j]:.2f} N·m ({mag[j] / (mag[j] + rel[j]) * 100:.1f}%)")
    print(f"  릴럭턴스 토크 {rel[j]:.2f} N·m ({rel[j] / (mag[j] + rel[j]) * 100:.1f}%)")
    print(f"표면 부착형 VM-L, 같은 전류: {spm:.2f} N·m (전류각 0도)")
if __name__ == "__main__":
    main()
