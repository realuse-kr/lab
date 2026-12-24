"""I1-8 전체 계산. 2차 ARX 계수 500벌의 흩어짐, 잡음의 크기와 데이터 길이를 바꾼 경우를 results.json에 적는다."""
import json
import numpy as np
from scipy.signal import lfilter
from i1_arx import N, TRUE, Ts, V_STD, a, clean_output, e_std, prbs_input
from spread_i18 import estimate_many, physical

NAMES = ["a1", "a2", "b1", "b2", "wn", "zeta", "gain"]
STEP_N = 100


def step(theta):
    """k = 0에서 0에서 1로 바뀌는 계단 입력의 응답 100샘플. 그 전에는 입력과 출력이 0"""
    return lfilter(np.r_[0, theta[2:]], np.r_[1, theta[:2]], np.ones(STEP_N))


def summary(T):
    G = np.c_[T, [physical(t) for t in T]]
    true = np.r_[TRUE, physical(TRUE)]
    mean, std = G.mean(axis=0), G.std(axis=0, ddof=1)
    columns = dict(true=true, one=G[0], mean=mean, std=std, min=G.min(axis=0), max=G.max(axis=0),
                   std_over_true_percent=100 * std / np.abs(true), mean_error_over_std=(mean - true) / std,
                   within_2std_percent=100 * np.mean(np.abs(G - mean) < 2 * std, axis=0))
    out = {n: {k: float(v[i]) for k, v in columns.items()} for i, n in enumerate(NAMES)}
    out["corr"] = np.corrcoef(T.T).tolist()
    out["complex_pole_sets"] = int(np.sum(T[:, 0] ** 2 - 4 * T[:, 1] < 0))
    return out


cases = {"base": {}, "noise_half": {"scale": 0.5}, "noise_double": {"scale": 2.0}, "data_4x": {"periods": 4}}
R = {"sets": 500, "samples": N, "noise_std": V_STD, "clean_output_std": float(clean_output(prbs_input()).std()), "cases": {}}
for name, kw in cases.items():
    T = estimate_many(**kw)
    R["cases"][name] = summary(T)
    print(name, f"식 {N * kw.get('periods', 1) - 2}개, 극점이 켤레 복소수인 데이터 {R['cases'][name]['complex_pole_sets']}벌")
    for n in NAMES:
        c = R["cases"][name][n]
        print(f"  {n:5s} 참 {c['true']:9.5f} 한 벌 {c['one']:9.5f} 평균 {c['mean']:9.5f} 표준편차 {c['std']:.5f}"
              f" ({c['std_over_true_percent']:.2f}%) 최소 {c['min']:9.5f} 최대 {c['max']:9.5f} ±2표준편차 안 {c['within_2std_percent']:.1f}%")
base = R["cases"]["base"]
print("기준 대비 표준편차의 비")
R["std_ratio_to_base"] = {k: {n: R["cases"][k][n]["std"] / base[n]["std"] for n in NAMES} for k in cases}
for k, v in R["std_ratio_to_base"].items():
    print(f"  {k}: " + ", ".join(f"{n} {x:.3f}" for n, x in v.items()))

T = estimate_many()
F = np.array([physical(t) for t in T])
total, decay = T[:, 0] + T[:, 1], F[:, 0] * F[:, 1]
S = np.array([step(t) for t in T])
peak = S.max(axis=1)
R["a1_plus_a2"] = dict(true=float(TRUE[:2].sum()), std=float(total.std(ddof=1)))
R["zeta_wn"] = dict(true=2.0, std=float(decay.std(ddof=1)), std_percent=float(100 * decay.std(ddof=1) / 2.0))
R["zeta_off_by_5_percent_sets"] = int(np.sum(np.abs(F[:, 1] - 0.4) > 0.02))
R["zeta_off_by_10_percent_sets"] = int(np.sum(np.abs(F[:, 1] - 0.4) > 0.04))
R["a1_farther_than_first_sets"] = int(np.sum(np.abs(T[1:, 0] - TRUE[0]) > abs(T[0, 0] - TRUE[0])))
M = np.c_[np.roll(T[:, 0], -1), T[:, 1:]]   # a1만 다음 데이터의 추정값으로 바꾼 계수
g = M[:, 2:].sum(axis=1) / (1 + M[:, 0] + M[:, 1])
R["gain_with_a1_of_next_set"] = dict(min=float(g.min()), max=float(g.max()), p025=float(np.percentile(g, 2.5)),
                                     p975=float(np.percentile(g, 97.5)), std=float(g.std(ddof=1)))
R["step"] = dict(peak_true=float(step(TRUE).max()), peak_true_time_s=float(step(TRUE).argmax() * Ts), peak_one=float(peak[0]),
                 peak_min=float(peak.min()), peak_max=float(peak.max()), peak_std=float(peak.std(ddof=1)),
                 peak_p025=float(np.percentile(peak, 2.5)), peak_p975=float(np.percentile(peak, 97.5)),
                 peak_over_1_3_sets=int(np.sum(peak > 1.3)))
W = estimate_many(C=a)                      # 출력에 백색잡음을 바로 더한 데이터(ARX 모델의 가정과 다르다)
R["white_output_noise"] = {n: dict(mean=float(W[:, i].mean()), std=float(W[:, i].std(ddof=1)), min=float(W[:, i].min()), max=float(W[:, i].max()))
                           for i, n in enumerate(NAMES[:4])}
R["e_std"] = float(e_std([1.0]))
for k in ("a1_plus_a2", "zeta_wn", "zeta_off_by_5_percent_sets", "zeta_off_by_10_percent_sets", "a1_farther_than_first_sets", "gain_with_a1_of_next_set",
          "step", "white_output_noise", "corr"):
    print(k, base["corr"] if k == "corr" else R[k])
R["draw"] = dict(theta=T.round(7).tolist())
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
