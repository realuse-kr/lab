"""I1-4.4 전체 계산: 네 잡음 × 네 모델의 편향·표준편차·계산 횟수·계단 응답 오차, ARX 모델의 진단값, 새 잡음에서 잰 예측 오차."""
import json
import numpy as np
from compare_i144 import NOISE, SEEDS
from i1_arx import N, TRUE, V_STD, a, clean_output, e_std, prbs_input
from i1_models import NAMES, estimate, prediction_error, simulate, stable

u = prbs_input()
y0 = clean_output(u)
L = lambda x: np.asarray(x).tolist()
rms = lambda r: float(np.sqrt(np.mean(np.square(r))))
corr = lambda r, m: float(r[m:] @ r[:-m] / (r @ r))              # m샘플 떨어진 값의 상관
span = lambda x: [float(np.min(x)), float(np.mean(x)), float(np.max(x))]
STEP = np.r_[0.0, np.ones(100)]
step_true = simulate(TRUE, STEP)
R = {"true": L(TRUE), "clean_std": float(y0.std()), "repeats": len(SEEDS), "seed": [SEEDS[0], SEEDS[-1]], "new_seed_offset": 1000,
     "e_std": dict(zip(NOISE, [float(e_std([1.0])), float(e_std([1.0, -0.8])), float(e_std(a)), float(V_STD * np.sqrt(1 - 0.81))])),
     "step": {"t": L(np.arange(101) * 0.05), "true": L(step_true)}, "noise": {}}

for name, v in NOISE.items():
    Y = [y0 + v(s) for s in SEEDS]
    Ynew = [y0 + v(s + 1000) for s in SEEDS]                     # 입력은 같고 잡음만 새로 뽑은 데이터
    d, sim, new = {}, {}, {}
    for kind in NAMES:
        runs = [estimate(kind, u, y) for y in Y]
        T = np.array([r[0] for r in runs])
        E = [prediction_error(kind, t, u, y) for t, y in zip(T, Y)]
        S = np.array([simulate(t, STEP) for t in T])
        std = T.std(0, ddof=1)
        bias = T.mean(0)[:4] - TRUE
        se = std / np.sqrt(len(T))
        sim[kind] = np.array([rms((y - simulate(t, u))[2:]) for t, y in zip(T, Y)])
        new[kind] = np.array([rms(prediction_error(kind, t, u, y)) for t, y in zip(T, Ynew)])
        d[kind] = {"one": L(T[0]), "bias": L(bias), "std": L(std), "se": L(se), "bias_over_se": L(bias / se[:4]),
                   "evals": span([r[1] for r in runs]), "pe_rms": span([rms(e) for e in E]), "new_pe_rms": span(new[kind]),
                   "sim_rms": span(sim[kind]), "lag1": span([corr(e, 1) for e in E]), "step_rmse": rms(S - step_true),
                   "unstable": int(sum(not stable(t) for t in T))}
        if T.shape[1] == 5:
            d[kind]["noise_coef"] = {"mean": float(T[:, 4].mean()), "std": float(std[4]), "min": float(T[:, 4].min()), "max": float(T[:, 4].max())}
        if kind == "ARX":
            d[kind]["lag1_all"] = [corr(e, 1) for e in E]
            d[kind]["lag1_over_limit"] = int(np.sum(np.abs(d[kind]["lag1_all"]) > 2 / np.sqrt(N - 2)))
            d[kind]["corr_mean_lag1_10"] = [float(np.mean([corr(e, m) for e in E])) for m in range(1, 11)]
    ratio = sim["ARX"] / sim["OE"]
    d["sim_ratio_ARX_OE"] = {"span": span(ratio), "all": L(ratio)}
    ok = np.abs(d["ARX"]["lag1_all"]) <= 2 / np.sqrt(N - 2)      # 상관이 백색잡음의 95% 범위 안인 데이터
    d["arx_check"] = {"both_ok": int(np.sum(ok & (ratio < 1.1))),  # 시뮬레이션 오차도 OE 모델의 1.1배보다 작은 데이터
                      "lag1_in": {"count": int(ok.sum()), "ratio": span(ratio[ok]) if ok.any() else None},
                      "lag1_out": {"count": int((~ok).sum()), "ratio": span(ratio[~ok]) if (~ok).any() else None}}
    best = np.argmin([new[k] for k in NAMES], axis=0)
    d["smallest_new_pe_count"] = {k: int(np.sum(best == i)) for i, k in enumerate(NAMES)}
    R["noise"][name] = d
    print(name)
    print("  모델     a1 편향  편향÷표준오차  표준편차  계산 횟수  계단 응답 오차  예측 오차 RMS  새 잡음의 예측 오차  시뮬레이션 오차  이웃 상관(최소·평균·최대)")
    for k in NAMES:
        x = d[k]
        print(f"  {k:5s} {x['bias'][0]:9.5f} {x['bias_over_se'][0]:9.1f} {x['std'][0]:13.5f} {x['evals'][1]:9.1f} {x['step_rmse']:12.4f} {x['pe_rms'][1]:14.4f}"
              f" {x['new_pe_rms'][1]:14.4f} {x['sim_rms'][1]:16.4f}      " + "  ".join(f"{z:.3f}" for z in x["lag1"]))
    print("  시뮬레이션 오차의 비 ARX ÷ OE (최소·평균·최대):", "  ".join(f"{z:.3f}" for z in d["sim_ratio_ARX_OE"]["span"]))
    print("  새 잡음의 예측 오차가 가장 작았던 횟수:", d["smallest_new_pe_count"])

MORE = range(10000, 15000)                                       # 1차 색잡음에서 새 seed로 5,000번 더 추정
R["more"] = {"seed": [MORE[0], MORE[-1]], "repeats": len(MORE)}
for kind in ("OE", "BJ"):
    T = np.array([estimate(kind, u, y0 + NOISE["1차 색잡음"](s))[0][:4] for s in MORE])
    bias, se = T.mean(0) - TRUE, T.std(0, ddof=1) / np.sqrt(len(T))
    R["more"][kind] = {"bias": L(bias), "se": L(se), "bias_over_se": L(bias / se)}
    print(f"1차 색잡음, {kind} 5,000번: f1의 편향 {bias[0]:.5f}, 표준오차 {se[0]:.5f}, 편향 ÷ 표준오차", np.round(bias / se, 1))
print("ARX 모델의 이웃 상관이 ±2/√506을 넘은 횟수:", {k: x["ARX"]["lag1_over_limit"] for k, x in R["noise"].items()})
print("상관이 범위 안이고 시뮬레이션 오차의 비도 1.1보다 작은 횟수:", {k: x["arx_check"]["both_ok"] for k, x in R["noise"].items()})
c = R["noise"]["ARX 잡음"]["arx_check"]
print("ARX 잡음의 비 ARX ÷ OE (최소·평균·최대): 상관이 범위 안", np.round(c["lag1_in"]["ratio"], 3), " 범위 밖", np.round(c["lag1_out"]["ratio"], 3))
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
