"""I1-10.3 전체 계산. 잡음 두 가지 × 데이터 500벌에서 spectral과 2차 ARX의 주파수 응답을 참값, 서로와 비교한다."""
import json
import numpy as np
from scipy.signal import welch
from i1_arx import TRUE, Ts, a
from i1_orders import random_input
from i1_freq import true_frf
from overlay_i1103 import overlay

L = lambda x: np.asarray(x, float).tolist()
SEEDS = range(5000, 5500)
BANDS = ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10))


def bands(f, rel):
    """주파수 대역마다 칸 수, 500벌 × 칸 전체의 중앙값과 평균"""
    out = {}
    for lo, hi in BANDS:
        m = (f > lo) & (f <= hi)
        out[f"{lo}-{hi}Hz"] = {"bins": int(m.sum()), "median": float(np.median(rel[:, m])), "mean": float(rel[:, m].mean())}
    return out


fd = np.linspace(0, 10, 100001)[1:]                  # 참 주파수 응답의 봉우리를 찾는 촘촘한 격자
Gd = np.abs(true_frf(fd))
R = {"samples": 2032, "nperseg": 256, "noverlap": 128, "equations_arx": 2030, "true": L(TRUE),
     "true_peak": {"f_Hz": float(fd[np.argmax(Gd)]), "mag": float(Gd.max())}}

for name, C in (("arx", (1.0,)), ("white", tuple(a))):
    Es, Ea, T = [], [], []
    for s in SEEDS:
        f, gs, ga, t = overlay(s, C)
        Es.append(gs); Ea.append(ga); T.append(t)
    Es, Ea, T = np.array(Es), np.array(Ea), np.array(T)
    k = f > 0                                         # 0 Hz 칸은 나누기 전에 뺀다
    fk, Es, Ea = f[k], Es[:, k], Ea[:, k]
    G = true_frf(fk)
    rel_s, rel_a = np.abs(Es - G) / np.abs(G), np.abs(Ea - G) / np.abs(G)
    diff = np.abs(Ea - Es) / np.abs(Es)               # 두 곡선의 차이 ÷ |spectral|
    m2 = fk <= 2
    per_seed = np.median(diff[:, m2], axis=1)         # 벌마다 0~2 Hz 칸 25개의 중앙값
    R[name] = {"spectral": bands(fk, rel_s), "arx": bands(fk, rel_a), "arx_vs_spectral": bands(fk, diff),
               "arx_vs_spectral_0_2Hz_median": float(np.median(diff[:, m2])),
               "spectral_0_2Hz_median": float(np.median(rel_s[:, m2])), "arx_0_2Hz_median": float(np.median(rel_a[:, m2])),
               "per_seed_diff_0_2Hz": {"min": float(per_seed.min()), "median": float(np.median(per_seed)), "max": float(per_seed.max())},
               "mag_ratio_0_2Hz_median": {"spectral": float(np.median(np.abs(Es[:, m2]) / np.abs(G[m2]))),
                                          "arx": float(np.median(np.abs(Ea[:, m2]) / np.abs(G[m2])))},
               "coef_mean": L(T.mean(0)), "coef_std": L(T.std(0, ddof=1)),
               "seed5000": {"f": L(fk), "spectral_mag": L(np.abs(Es[0])), "arx_mag": L(np.abs(Ea[0])), "true_mag": L(np.abs(G)),
                            "coef": L(T[0]), "diff_0_2Hz_median": float(per_seed[0]),
                            "spectral_err_0_2Hz_median": float(np.median(rel_s[0, m2])), "arx_err_0_2Hz_median": float(np.median(rel_a[0, m2])),
                            "at_true_peak_bin": {"f_Hz": float(fk[np.argmax(np.abs(G))]), "spectral": float(np.abs(Es[0, np.argmax(np.abs(G))])),
                                                 "arx": float(np.abs(Ea[0, np.argmax(np.abs(G))])), "true": float(np.abs(G).max())},
                            "arx_mag_decreasing_all_bins": bool(np.all(np.diff(np.abs(Ea[0])) < 0)),
                            "mag_max_rel_diff_0_2Hz": {"spectral_vs_true": float(np.max(np.abs(np.abs(Es[0, m2]) - np.abs(G[m2])) / np.abs(G[m2]))),
                                                       "arx_vs_true": float(np.max(np.abs(np.abs(Ea[0, m2]) - np.abs(G[m2])) / np.abs(G[m2]))),
                                                       "arx_vs_spectral": float(np.max(np.abs(np.abs(Ea[0, m2]) - np.abs(Es[0, m2])) / np.abs(Es[0, m2])))},
                            "spectral_peak": [float(fk[np.argmax(np.abs(Es[0]))]), float(np.abs(Es[0]).max())],
                            "arx_peak": [float(fk[np.argmax(np.abs(Ea[0]))]), float(np.abs(Ea[0]).max())]}}
    print(name, json.dumps({x: y for x, y in R[name].items() if x != "seed5000"}, ensure_ascii=False))
    print(name, "seed5000", json.dumps({x: y for x, y in R[name]["seed5000"].items() if not x.endswith("mag") and x != "f"}))
R["bins_0_2Hz"] = int(np.sum((fk > 0) & (fk <= 2)))
fu, Puu = welch(random_input(1, 2032), fs=1 / Ts, nperseg=256)  # 입력 스펙트럼. 4샘플 유지 때문에 5 Hz, 10 Hz에서 작다
low = Puu[(fu > 0) & (fu <= 1)].mean()
R["input_psd_ratio"] = {"min_0_2Hz": float(Puu[(fu > 0) & (fu <= 2)].min() / low), "5Hz": float(Puu[np.argmin(np.abs(fu - 5))] / low), "10Hz": float(Puu[-1] / low),
                        "true_mag_5Hz": float(np.abs(true_frf([5.0])[0])), "true_mag_10Hz": float(np.abs(true_frf([10.0])[0]))}
print("input_psd_ratio", R["input_psd_ratio"])
R["df_Hz"] = float(fk[0])
R["segments"] = (2032 - 256) // 128 + 1                # 256샘플 구간을 128샘플씩 밀며 나눈 수
print("true_peak", R["true_peak"], "bins_0_2Hz", R["bins_0_2Hz"], "df_Hz", R["df_Hz"], "segments", R["segments"])
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
