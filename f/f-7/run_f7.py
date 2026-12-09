"""F-7: 데이터시트의 잡음 밀도를 샘플 값의 표준편차로 바꾸기.

가상 가속도계: 잡음 밀도 n = 25 ug/sqrt(Hz), 백색 잡음.
센서는 샘플 주기 dt 동안 들어온 잡음을 평균해 한 샘플로 낸다고 둔다.
이 평균이 담는 대역폭은 0~fs/2이므로 샘플 표준편차의 계산값은 n*sqrt(fs/2)이다.
"""
import json
import numpy as np

N_DENS = 25.0        # 잡음 밀도 n [ug/sqrt(Hz)] (가상 값)
FS0 = 20000.0        # 잡음을 만드는 고속 시간 격자 [Hz]
N_OUT = 100000       # 샘플 주기마다 만드는 출력 샘플 수
DTS_MS = [1, 2, 5, 10]  # 샘플 주기 [ms]

rng = np.random.default_rng(7)
rows = []
for dt_ms in DTS_MS:
    fs = 1000.0 / dt_ms
    m = int(round(FS0 / fs))                      # 한 샘플 주기 안의 고속 점 수
    sigma0 = N_DENS * np.sqrt(FS0 / 2)            # 고속 격자의 백색 잡음 표준편차
    w = sigma0 * rng.standard_normal(N_OUT * m)
    y = w.reshape(N_OUT, m).mean(axis=1)          # 샘플 주기 동안 평균한 센서 출력
    calc = N_DENS * np.sqrt(fs / 2)
    meas = y.std(ddof=1)
    rows.append({"dt_ms": dt_ms, "fs_hz": fs, "sigma_calc_ug": round(calc, 1),
                 "sigma_sim_ug": round(float(meas), 1),
                 "rel_diff_pct": round(float((meas / calc - 1) * 100), 2)})
    print(f"dt {dt_ms:>2} ms (fs {fs:>6.0f} Hz): 계산값 {calc:6.1f} ug, "
          f"모의 센서 {meas:6.1f} ug, 차이 {(meas / calc - 1) * 100:+.2f} %")

# 시뮬레이션에서 표준편차를 고정하고 dt만 바꾸면 잡음 밀도가 달라진다
SIG_FIX = 559.0
dens_fixed = {dt: round(SIG_FIX / np.sqrt(1000.0 / dt / 2), 1) for dt in (1, 10)}
print(f"표준편차 {SIG_FIX:.0f} ug 고정 시 잡음 밀도: 1 ms {dens_fixed[1]} , 10 ms {dens_fixed[10]} ug/sqrt(Hz)")

json.dump({"noise_density_ug_rtHz": N_DENS, "fs0_hz": FS0, "n_out": N_OUT, "seed": 7,
           "rows": rows, "fixed_sigma_ug": SIG_FIX,
           "density_if_sigma_fixed": {"1ms": dens_fixed[1], "10ms": dens_fixed[10]}},
          open("results_f7.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
