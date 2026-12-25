"""M0-13 전체 계산. 세 상과 c상 결상(Y 결선)의 합성 기자력, 정방향·역방향 성분, 상 순서를 바꾼 경우, 극쌍수 4의 기계각."""
import json
import numpy as np
import m0_motor as mm
from field_m013 import AXES, report, resultant, three_phase

L = lambda x: np.asarray(x, float).tolist()
TH = np.arange(0.0, 361.0, 1.0)                          # 전기각 0°~360°, 1° 간격 361점
TH_ONE = TH[:-1]                                          # 한 주기 360점(360°는 0°와 같다)
wrap = lambda d: (d + 180.0) % 360.0 - 180.0              # 각도 차이를 −180°~180°로

def split(amp, phase_deg, axis_rad, theta_deg):
    """i = amp·cos(θ + φ)인 권선의 기자력을 정방향(θ 쪽으로 도는)·역방향 벡터로 나눈다(복소수 표기)"""
    th, ph = np.radians(theta_deg), np.radians(phase_deg)
    fwd = 0.5 * amp * np.exp(1j * (th + ph + axis_rad))
    bwd = 0.5 * amp * np.exp(1j * (axis_rad - th - ph))
    return fwd, bwd

R = {"theta_grid": {"start_deg": 0.0, "stop_deg": 360.0, "step_deg": 1.0, "points": len(TH)}}

# 1) 세 상: 120°씩 어긋난 사인파 전류
i3 = three_phase(TH)
mx, my, mag, ang = resultant(i3)
R["three"] = {"mag_min": float(mag.min()), "mag_max": float(mag.max()), "mag_dev_from_1p5_max": float(np.max(np.abs(mag - 1.5))),
              "angle_minus_theta_max_abs_deg": float(np.max(np.abs(wrap(ang - TH)))),
              "current_sum_max_abs": float(np.max(np.abs(i3.sum(axis=1))))}
fb = [split(1.0, ph, ax, TH) for ph, ax in zip((0.0, -120.0, 120.0), AXES)]
fwd, bwd = sum(f for f, _ in fb), sum(b for _, b in fb)
R["three"].update({"forward_mag_min": float(np.abs(fwd).min()), "forward_mag_max": float(np.abs(fwd).max()),
                   "backward_mag_max": float(np.abs(bwd).max()),
                   "split_rebuild_err_max": float(np.max(np.abs((fwd + bwd) - (mx + 1j * my))))})
sel = np.isin(TH, [0.0, 30.0, 60.0, 90.0])
R["three"]["table"] = {"theta_deg": L(TH[sel]), "i_abc": L(i3[sel]), "mx": L(mx[sel]), "my": L(my[sel]), "mag": L(mag[sel]), "angle_deg": L(ang[sel])}

# 2) b상과 c상의 전류를 맞바꾼 경우: 방향이 −θ로 도는지
_, _, mag_s, ang_s = resultant(i3[:, [0, 2, 1]])
R["swap_bc"] = {"mag_dev_from_1p5_max": float(np.max(np.abs(mag_s - 1.5))),
                "angle_plus_theta_max_abs_deg": float(np.max(np.abs(wrap(ang_s + TH))))}

# 3) c상 결상, Y 결선: i_c = 0, 중성점에서 i_a + i_b = 0. i_a의 최댓값은 1로 둔다(가정)
ia = np.cos(np.radians(TH))
i2 = np.column_stack([ia, -ia, np.zeros_like(ia)])
mx2, my2, mag2, ang2 = resultant(i2)
live = mag2 > 1e-9
fb2 = [split(1.0, 0.0, AXES[0], TH), split(1.0, 180.0, AXES[1], TH)]      # −cos θ = cos(θ + 180°)
fwd2, bwd2 = sum(f for f, _ in fb2), sum(b for _, b in fb2)
R["open_c"] = {"mag_min": float(mag2.min()), "mag_max": float(mag2.max()), "sqrt3": float(np.sqrt(3.0)),
               "mag_max_minus_sqrt3": float(mag2.max() - np.sqrt(3.0)),
               "mag_vs_sqrt3_abs_cos_err_max": float(np.max(np.abs(mag2 - np.sqrt(3.0) * np.abs(ia)))),
               "angles_deg_when_nonzero": sorted({round(float(a), 9) for a in ang2[live]}),
               "zero_points_deg": L(TH_ONE[mag2[:-1] <= 1e-9]),
               "current_sum_max_abs": float(np.max(np.abs(i2.sum(axis=1)))),
               "forward_mag": float(np.abs(fwd2).max()), "forward_mag_min": float(np.abs(fwd2).min()),
               "backward_mag": float(np.abs(bwd2).max()), "backward_mag_min": float(np.abs(bwd2).min()),
               "split_rebuild_err_max": float(np.max(np.abs((fwd2 + bwd2) - (mx2 + 1j * my2))))}
R["open_c"]["table"] = {"theta_deg": L(TH[sel]), "mag": L(mag2[sel]), "angle_deg": L(ang2[sel])}

# 4) 극쌍수: 전기각 한 바퀴가 기계각으로 얼마인가
p = mm.load()["motors"]["VM-S"]["p"]
R["pole_pairs"] = {"p": p, "mech_deg_per_electrical_turn": 360.0 / p}

# 그림용 곡선
R["curves"] = {"theta_deg": L(TH), "three_mag": L(mag), "three_angle_unwrapped_deg": L(np.degrees(np.unwrap(np.radians(ang)))),
               "open_mag": L(mag2), "open_angle_deg": [float(a) if ok else None for a, ok in zip(ang2, live)],          # 크기 0인 점은 방향 없음(null)
               "three_mx": L(mx), "three_my": L(my), "open_mx": L(mx2), "open_my": L(my2)}

if __name__ == "__main__":
    report(TH[sel], i3[sel], "세 상에 전류가 흐를 때")
    report(TH[sel], i2[sel], "c상이 끊겼을 때")
    t, o = R["three"], R["open_c"]
    print(f"전기각 0°~360°, 1° 간격 {len(TH)}점")
    print(f"세 상: 크기 {t['mag_min']:.15f} ~ {t['mag_max']:.15f}, |크기 - 1.5| 최대 {t['mag_dev_from_1p5_max']:.2e}")
    print(f"세 상: |방향 - θ| 최대 {t['angle_minus_theta_max_abs_deg']:.2e}°, |i_a + i_b + i_c| 최대 {t['current_sum_max_abs']:.2e}")
    print(f"세 상: 정방향 성분 크기 {t['forward_mag_min']:.6f} ~ {t['forward_mag_max']:.6f}, 역방향 성분 크기 최대 {t['backward_mag_max']:.2e}")
    print(f"b, c 맞바꿈: |크기 - 1.5| 최대 {R['swap_bc']['mag_dev_from_1p5_max']:.2e}, |방향 + θ| 최대 {R['swap_bc']['angle_plus_theta_max_abs_deg']:.2e}°")
    print(f"c상 결상: 크기 {o['mag_min']:.2e} ~ {o['mag_max']:.6f} (√3 = {o['sqrt3']:.6f}), 방향 {o['angles_deg_when_nonzero']}°, 크기 0인 전기각 {o['zero_points_deg']}°")
    print(f"c상 결상: 정방향 성분 {o['forward_mag']:.6f}, 역방향 성분 {o['backward_mag']:.6f}, |i_a + i_b + i_c| 최대 {o['current_sum_max_abs']:.2e}")
    print(f"극쌍수 p = {p}: 전기각 360° = 기계각 {360.0 / p:.1f}°")
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
