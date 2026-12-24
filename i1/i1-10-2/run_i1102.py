"""I1-10.2 전체 계산. 구간 길이 64~1024의 오차, 잡음 없는 출력의 추정값, 봉우리, 그림용 곡선, 연습문제."""
import json
import numpy as np
from i1_arx import TRUE, Ts, clean_output, e_std, noise
from i1_orders import random_input
from i1_freq import spectral, true_frf
from window_i1102 import evaluate, n, u, y0

L_ALL = (64, 128, 256, 512, 1024)
F = lambda x: np.asarray(x, float).tolist()
rel_of = lambda E, G, m: np.abs(E - G)[..., m] / np.abs(G[m])          # 칸마다 |추정 - 참| ÷ |참|

ff = np.arange(1, 30001) * 1e-4                                         # 0.0001~3 Hz, 참 주파수 응답의 촘촘한 격자
Gf = np.abs(true_frf(ff))
R = {"samples": n, "Ts_s": Ts, "seeds": [5000, 5499], "input_first": float(u[0]), "a1_a2": F(TRUE[:2]), "e_std": float(e_std((1.0,))),
     "true_fine": {"peak": float(Gf.max()), "peak_Hz": float(ff[Gf.argmax()]), "f": F(ff[::100]), "mag": F(Gf[::100])}}
per_seed = {}
for L in L_ALL:
    E, f, G, m = evaluate(L)
    _, g0 = spectral(u, y0, L)                                          # 잡음 없는 출력으로 같은 계산
    segs = (n - L) // (L // 2) + 1
    used = (segs - 1) * (L // 2) + L                                    # 마지막 구간이 끝나는 샘플 수
    _, gu = spectral(u[:used], y0[:used], L)
    _, gs = spectral(u[:used - 1], y0[:used - 1], L)
    rel = rel_of(E, G, m)
    peaks = np.abs(E[:, m]).max(1)
    Em = E.mean(0)
    per_seed[L] = rel.mean(1)
    R[str(L)] = {
        "segments": segs, "used_samples": used, "unused_tail": n - used,
        "tail_check_same": float(np.max(np.abs(gu - g0))), "one_less_differs": float(np.max(np.abs(gs - g0))),
        "df_Hz": float(f[1]), "bins_0_2Hz": int(m.sum()), "bins_Hz_first_last": [float(f[m][0]), float(f[m][-1])],
        "true_peak_on_bins": float(np.abs(G[m]).max()), "true_peak_bin_Hz": float(f[m][np.abs(G[m]).argmax()]),
        "peak_mean": float(peaks.mean()), "peak_std": float(peaks.std(ddof=1)), "peak_min": float(peaks.min()), "peak_max": float(peaks.max()),
        "peak_above_true_count": int(np.sum(peaks > np.abs(G[m]).max())),
        "peak_of_mean_curve": float(np.abs(Em[m]).max()), "peak_noisefree": float(np.abs(g0[m]).max()),
        "rel_err_0_2Hz_mean": float(rel.mean()), "rel_err_0_2Hz_median": float(np.median(rel)),
        "bias_0_2Hz": float(rel_of(Em, G, m).mean()),
        "spread_0_2Hz": float((np.abs(E - Em).mean(0)[m] / np.abs(G[m])).mean()),
        "noisefree_rel_err_0_2Hz": float(rel_of(g0, G, m).mean()),
        "f": F(f[f <= 3]), "true_mag": F(np.abs(G[f <= 3])), "seed5000_mag": F(np.abs(E[0][f <= 3])),
        "mean_curve_mag": F(np.abs(Em[f <= 3])), "noisefree_mag": F(np.abs(g0[f <= 3]))}
    R[str(L)]["spread_times_sqrt_segments"] = float(R[str(L)]["spread_0_2Hz"] * np.sqrt(segs))

W = np.array([per_seed[L] for L in L_ALL])                              # 벌마다 0~2 Hz 상대 오차 평균
best = W.argmin(0)
R["best_length_count"] = {str(L): int(np.sum(best == i)) for i, L in enumerate(L_ALL)}
R["seeds_256_below_128"] = int(np.sum(per_seed[256] < per_seed[128]))



def scan(u2, lengths):
    """입력 u2(잡음 seed 5000~5499)로 구간 길이마다 0~2 Hz 상대 오차 평균, 치우침, 흩어짐을 센다"""
    n2, y2, out = len(u2), clean_output(u2), {}
    for L in lengths:
        E = []
        for s in range(5000, 5500):
            f, g = spectral(u2, y2 + noise(s, n2), L)
            E.append(g)
        E, G = np.array(E), true_frf(f)
        m = (f > 0) & (f <= 2)
        Em = E.mean(0)
        out[str(L)] = {"segments": (n2 - L) // (L // 2) + 1, "rel_err_0_2Hz_mean": float(rel_of(E, G, m).mean()),
                       "bias_0_2Hz": float(rel_of(Em, G, m).mean()),
                       "spread_0_2Hz": float((np.abs(E - Em).mean(0)[m] / np.abs(G[m])).mean())}
    return out


# 데이터를 4,064샘플로 늘린 경우(본문)와 입력의 seed를 3으로 바꾼 경우(연습문제)
R["data_4064"] = scan(random_input(1, 4064), L_ALL + (2048,))
R["exercise_input_seed3"] = scan(random_input(3, n), L_ALL)

for k, v in R.items():
    if isinstance(v, dict):
        print(k, {i: j for i, j in v.items() if not isinstance(j, list) or len(j) <= 2})
    else:
        print(k, v)
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
