"""I1-10 전체 계산. 데이터 500벌(seed 5000~5499)로 한 주기와 3주기 평균의 주파수 응답 오차를 대역별로 세고,
오차를 입력이 만든 출력 성분과 잡음 성분으로 나눠 본다."""
import json
import numpy as np
from i1_arx import N, TRUE, Ts, a, clean_output, e_std, noise, prbs_input
from i1_freq import etfe, true_frf
from frf_i110 import F, K, frf

L = lambda x: np.asarray(x, float).tolist()
SEEDS = range(5000, 5500)
BANDS = ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10))
u = prbs_input(4)
y0 = clean_output(u)
G = true_frf(F)
U = np.fft.rfft(u[:N])[K]                                     # 한 주기 입력의 FFT. 네 주기가 같다
rel = lambda g: np.abs(g - G) / np.abs(G)                     # 상대 오차 |추정 − 참| ÷ |참|
phase = lambda g, g0: np.abs(np.degrees(np.angle(g / g0)))   # 위상 오차 [도]

E1, E3, V1, V3 = [], [], [], []
for s in SEEDS:
    v = noise(s, 4 * N)
    y = y0 + v
    E1.append(frf(u[N:2 * N], y[N:2 * N], 0))                 # 두 번째 주기 하나
    E3.append(frf(u, y, 1))                                   # 첫 주기를 버린 3주기 평균
    V1.append(np.fft.rfft(v[N:2 * N])[K])                     # 같은 구간의 잡음 v만의 FFT
    V3.append(np.fft.rfft(v.reshape(4, N)[1:].mean(axis=0))[K])
E1, E3, V1, V3 = map(np.array, (E1, E3, V1, V3))
R1, R3 = rel(E1), rel(E3)
signal = np.abs(G * U)                                        # 출력 FFT 중 입력이 만든 성분의 크기
noise1, noise3 = (np.sqrt(np.mean(np.abs(V) ** 2, axis=0)) for V in (V1, V3))  # 잡음 성분의 RMS(500벌)


def band(lo, hi):
    m = (F > lo) & (F <= hi)
    out = {"bins": int(m.sum())}
    for name, R, E in (("one_period", R1, E1), ("three_periods", R3, E3)):
        out[name] = {"median": float(np.median(R[:, m])), "mean": float(R[:, m].mean()), "p90": float(np.percentile(R[:, m], 90)),
                     "over_1_fraction": float(np.mean(R[:, m] > 1)), "phase_median_deg": float(np.median(phase(E[:, m], G[m])))}
    out["median_ratio_three_over_one"] = out["three_periods"]["median"] / out["one_period"]["median"]
    out["noise_rms_ratio_three_over_one"] = float(np.sqrt(np.sum(noise3[m] ** 2) / np.sum(noise1[m] ** 2)))
    out["input_amp_mean"] = float(np.abs(U[m]).mean())
    out["true_mag_mean"] = float(np.abs(G[m]).mean())
    return out


R = {"bin_spacing_Hz": float(F[1] - F[0]), "bins_used": len(K), "excluded_bins_Hz": [127 / (N * Ts)],
     "input_amp_excluded_bin": float(np.abs(np.fft.rfft(u[:N])[127])), "f": L(F), "true_mag": L(np.abs(G)),
     "bands": {f"{lo}-{hi}Hz": band(lo, hi) for lo, hi in BANDS}, "inv_sqrt3": float(1 / np.sqrt(3))}
i = int(np.argmax(np.abs(G)))
R["true"] = {"a1_a2": L(TRUE[:2]), "e_std": float(e_std((1.0,))), "peak_f_Hz": float(F[i]), "peak_mag": float(abs(G[i])), "mag_5Hz": float(abs(true_frf([5.0])[0])),
             "mag_9Hz": float(abs(true_frf([9.0])[0])), "mag_first_bin": float(abs(G[0])), "mag_last_bin": float(abs(G[-1])), "last_bin_Hz": float(F[-1])}

# 추정값 − 참값 = 잡음의 FFT ÷ 입력의 FFT 인지 확인(시작 과도 응답이 남아 있으면 어긋난다)
R["identity_max_difference"] = {"one_period": float(np.abs(R1 - np.abs(V1) / signal).max()),
                                "three_periods": float(np.abs(R3 - np.abs(V3) / signal).max())}
over1, over3 = noise1 > signal, noise3 > signal
R["components"] = {"signal": L(signal), "noise_rms_one": L(noise1), "noise_rms_three": L(noise3), "input_amp": L(np.abs(U)),
                   "noise_peak_f_Hz": {"one_period": float(F[np.argmax(noise1)]), "three_periods": float(F[np.argmax(noise3)])},
                   "first_f_noise_over_signal": {"one_period": float(F[np.argmax(over1)]), "three_periods": float(F[np.argmax(over3)])},
                   "bins_noise_over_signal": {"one_period": int(over1.sum()), "three_periods": int(over3.sum())},
                   "bins_after_first_crossing_noise_below": {"one_period": int(np.sum(~over1[np.argmax(over1):])),
                                                             "three_periods": int(np.sum(~over3[np.argmax(over3):]))}}

# 첫 주기를 버리는 이유: 잡음이 없는 출력에서 첫 주기와 두 번째 주기를 따로 쓴다
c1, c2 = rel(frf(u[:N], y0[:N], 0)), rel(frf(u[N:2 * N], y0[N:2 * N], 0))
R["noise_free"] = {"first_period": {f"{lo}-{hi}Hz": float(np.median(c1[(F > lo) & (F <= hi)])) for lo, hi in BANDS},
                   "first_period_max": float(c1.max()), "second_period_max": float(c2.max())}

# 공통 함수 i1_freq.etfe와 같은 값인지 확인(etfe는 5 Hz 칸도 나누므로 그 칸은 비교에서 뺀다)
with np.errstate(divide="ignore", invalid="ignore"):
    f_all, g_all = etfe(u, y0 + noise(5000, 4 * N), skip=1)
R["same_as_i1_freq_etfe"] = float(np.abs(g_all[K - 1] - E3[0]).max())

m2 = F <= 2
R["seed5000"] = {"max_mag_rel_err_0_2Hz": {"one_period": float(np.max(np.abs(np.abs(E1[0, m2]) - np.abs(G[m2])) / np.abs(G[m2]))),
                                         "three_periods": float(np.max(np.abs(np.abs(E3[0, m2]) - np.abs(G[m2])) / np.abs(G[m2])))},
                 "one_mag": L(np.abs(E1[0])), "three_mag": L(np.abs(E3[0])), "one_phase_deg": L(np.degrees(np.angle(E1[0]))),
                 "three_phase_deg": L(np.degrees(np.angle(E3[0]))), "true_phase_deg": L(np.degrees(np.angle(G)))}

# 연습문제: 잡음을 백색 측정 잡음(C = A)으로 바꾼다
X1, X3 = [], []
for s in SEEDS:
    y = y0 + noise(s, 4 * N, tuple(a))
    X1.append(rel(frf(u[N:2 * N], y[N:2 * N], 0)))
    X3.append(rel(frf(u, y, 1)))
X1, X3 = np.array(X1), np.array(X3)
R["exercise_white"] = {f"{lo}-{hi}Hz": {"one_period": float(np.median(X1[:, (F > lo) & (F <= hi)])),
                                        "three_periods": float(np.median(X3[:, (F > lo) & (F <= hi)]))} for lo, hi in BANDS}

for k, x in R.items():
    if k in ("f", "true_mag", "seed5000"):
        continue
    if k == "components":
        x = {i: j for i, j in x.items() if not isinstance(j, list)}
    print(k, x)
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
