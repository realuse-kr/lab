"""F-7.2: 분산(표준편차)과 PSD로 두 센서의 잡음을 비교하기.

가상 센서 A: 출력 1000 Hz, 샘플 표준편차 559.0 ug
가상 센서 B: 출력 100 Hz, 샘플 표준편차 250.0 ug
두 센서 모두 0~fs/2에서 백색 잡음이라고 둔다.
관심 대역 0~10 Hz에 든 잡음의 표준편차를 계산값과 모의 신호로 비교한다.
"""
import json
import numpy as np

SENSORS = {"A": (1000.0, 559.0), "B": (100.0, 250.0)}  # (fs [Hz], 샘플 표준편차 [ug])
BAND = 10.0      # 관심 대역 상한 [Hz]
T = 2000.0       # 모의 신호 길이 [s]

rng = np.random.default_rng(3)
out = {"band_hz": BAND, "duration_s": T, "seed": 3, "sensors": {}}
for name, (fs, sigma) in SENSORS.items():
    var = sigma ** 2                       # 분산 [ug^2]
    psd = var / (fs / 2)                   # 단측 PSD [ug^2/Hz], 백색 잡음
    dens = np.sqrt(psd)                    # 잡음 밀도 [ug/sqrt(Hz)]
    band_calc = np.sqrt(psd * BAND)        # 0~10 Hz 표준편차 계산값
    x = sigma * rng.standard_normal(int(T * fs))
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[f > BAND] = 0                        # 10 Hz 위 성분을 지운 이상적 저역통과
    band_sim = np.fft.irfft(X, n=len(x)).std()
    out["sensors"][name] = {"fs_hz": fs, "sigma_ug": sigma, "variance_ug2": round(var, 1),
                            "psd_ug2_per_hz": round(psd, 1), "density_ug_rtHz": round(dens, 2),
                            "band_sigma_calc_ug": round(band_calc, 1),
                            "band_sigma_sim_ug": round(float(band_sim), 1),
                            "sample_sigma_sim_ug": round(float(x.std(ddof=1)), 1)}
    print(f"센서 {name}: fs {fs:.0f} Hz, 표준편차 {sigma:.1f} ug, 분산 {var:.0f} ug^2, "
          f"PSD {psd:.1f} ug^2/Hz ({dens:.2f} ug/sqrt(Hz)), "
          f"0~10 Hz 표준편차 계산 {band_calc:.1f} ug / 모의 {band_sim:.1f} ug")
json.dump(out, open("results_f72.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
