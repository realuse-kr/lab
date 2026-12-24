"""I1-11.3 전체 계산. 잡음 두 가지 × 데이터 500벌에서 ARX 모델과 상태공간 모델의 검증 RMS, seed 5000의 출력."""
import json
import numpy as np
from i1_arx import N, TRUE, a, clean_output, e_std, least_squares, noise, prbs_input
from i1_models import simulate
from i1_orders import random_input
from i1_subspace import n4sid
from compare_i1113 import sim_ss

L = lambda x: np.asarray(x, float).tolist()
rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
SEEDS = range(5000, 5500)
u, uv = prbs_input(), random_input(2, N)
y0, yv0 = clean_output(u), clean_output(uv)
tp = np.roots(np.r_[1, TRUE[:2]]); tp = tp[np.argmax(tp.imag)]
stat = lambda x: {"mean": float(np.mean(x)), "median": float(np.median(x)), "min": float(np.min(x)), "max": float(np.max(x))}

R = {"samples": N, "seeds": [SEEDS[0], SEEDS[-1]], "validation_seed_offset": 1000, "true_theta": L(TRUE),
     "true_pole": [float(tp.real), float(tp.imag)], "true_gain": float(TRUE[2:].sum() / (1 + TRUE[:2].sum())),
     "uv_first": float(uv[0]), "yv0_rms": rms(yv0), "e_std": {"arx": float(e_std((1.0,))), "white": float(e_std(tuple(a)))}}
for name, C in (("arx", (1.0,)), ("white", tuple(a))):
    V = {k: [] for k in ("arx_meas", "arx_clean", "ss_meas", "ss_clean", "noise_rms")}
    TH, PA, PS, GA, GS, DS, SV = [], [], [], [], [], [], []
    for s in SEEDS:
        y = y0 + noise(s, N, C)
        v = noise(s + 1000, N, C); yv = yv0 + v
        t = least_squares(u, y); ya = simulate(t, uv)
        sv, A, B, Cm, D = n4sid(u, y); ys = sim_ss(A, B, Cm, D, uv)
        V["arx_meas"].append(rms(yv - ya)); V["arx_clean"].append(rms(yv0 - ya))
        V["ss_meas"].append(rms(yv - ys)); V["ss_clean"].append(rms(yv0 - ys)); V["noise_rms"].append(rms(v))
        TH.append(t); PA.append(np.sort_complex(np.roots(np.r_[1, t[:2]]))); GA.append(t[2:].sum() / (1 + t[:2].sum()))
        ev = np.linalg.eigvals(A); PS.append(ev[np.argmax(ev.imag)]); DS.append(D.item())
        GS.append((Cm @ np.linalg.solve(np.eye(2) - A, B) + D).item()); SV.append(sv[:4] / sv[0])
        if s == 5000:
            R[f"seed5000_{name}"] = {"t_s": L(np.arange(N) * 0.05), "uv": L(uv), "yv0": L(yv0), "yv": L(yv), "arx": L(ya), "ss": L(ys),
                                    "theta_arx": L(t), "arx_poles": [L(np.roots(np.r_[1, t[:2]]).real), L(np.roots(np.r_[1, t[:2]]).imag)], "A": L(A), "B": L(B), "C": L(Cm), "D": float(D.item()),
                                    "rms": {"arx": [rms(yv - ya), rms(yv0 - ya)], "ss": [rms(yv - ys), rms(yv0 - ys)], "noise": rms(v)},
                                    "cross_term": {"arx": float(2 * np.mean((yv0 - ya) * v)), "ss": float(2 * np.mean((yv0 - ys) * v))}}
    V = {k: np.array(x) for k, x in V.items()}; TH, PA, PS = np.array(TH), np.array(PA), np.array(PS)
    win_meas, win_clean = V["ss_meas"] < V["arx_meas"], V["ss_clean"] < V["arx_clean"]
    cross = lambda m, c: V[m] ** 2 - V[c] ** 2 - V["noise_rms"] ** 2
    R[name] = {"rms": {k: stat(x) for k, x in V.items()},
               "val_rms_measured": {"arx": [float(V["arx_meas"].mean()), float(np.median(V["arx_meas"]))], "ss": [float(V["ss_meas"].mean()), float(np.median(V["ss_meas"]))]},
               "val_rms_noisefree": {"arx": [float(V["arx_clean"].mean()), float(np.median(V["arx_clean"]))], "ss": [float(V["ss_clean"].mean()), float(np.median(V["ss_clean"]))]},
               "ss_better_count_noisefree": int(win_clean.sum()), "ss_better_count_measured": int(win_meas.sum()),
               "arx_better_count_noisefree": int(np.sum(V["arx_clean"] < V["ss_clean"])), "arx_better_count_measured": int(np.sum(V["arx_meas"] < V["ss_meas"])),
               "noise_rms_mean_square": float(np.mean(V["noise_rms"] ** 2)), "meas_mean_square": {"arx": float(np.mean(V["arx_meas"] ** 2)), "ss": float(np.mean(V["ss_meas"] ** 2))}, "clean_mean_square": {"arx": float(np.mean(V["arx_clean"] ** 2)), "ss": float(np.mean(V["ss_clean"] ** 2))},
               "same_winner_count": int(np.sum(win_meas == win_clean)),
               "diff_ss_minus_arx_noisefree": stat(V["ss_clean"] - V["arx_clean"]), "diff_ss_minus_arx_measured": stat(V["ss_meas"] - V["arx_meas"]),
               "cross_term_arx": stat(cross("arx_meas", "arx_clean")), "cross_term_ss": stat(cross("ss_meas", "ss_clean")),
               "arx_theta_mean": L(TH.mean(0)), "arx_theta_std": L(TH.std(0, ddof=1)),
               "arx_complex_pole_count": int(np.sum(np.abs(PA.imag).max(1) > 0)), "arx_pole_abs_max": stat(np.abs(PA).max(1)),
               "arx_pole_abs_min": stat(np.abs(PA).min(1)),
               "arx_gain": stat(GA), "ss_pole_mean": [float(PS.real.mean()), float(PS.imag.mean())], "ss_pole_abs_mean": float(np.abs(PS).mean()),
               "ss_gain": stat(GS), "ss_D": stat(DS), "ss_sv_ratio_mean": L(np.mean(SV, 0)),
               "arx_unstable_count": int(np.sum(np.abs(PA).max(1) >= 1)), "ss_unstable_count": int(np.sum(np.abs(PS) >= 1)),
               "per_seed": {k: L(x) for k, x in V.items()}}
for k, x in R.items():
    if isinstance(x, dict):
        x = {i: j for i, j in x.items() if i not in ("per_seed", "t_s", "uv", "yv0", "yv", "arx", "ss")}
    print(k, x)
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
