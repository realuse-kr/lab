"""I1-4.2 전체 계산: 한 번 추정, 과거의 시뮬레이션 출력을 쓰는 예측, 500번 반복, 계단 응답, 시작값 확인, 잡음이 다른 데이터."""
import json
import numpy as np
from i1_arx import N, TRUE, V_STD, a, clean_output, noise, p, prbs_input, regressors
from i1_models import color_noise, estimate, prediction_error, simulate
from oe_i142 import fit_oe

REP, S0 = p["repeats"], p["noise_first_seed"]
u = prbs_input()
y0 = clean_output(u)
L = lambda x: np.asarray(x).tolist()
rms = lambda r: float(np.sqrt(np.mean(np.asarray(r) ** 2)))
lag1 = lambda r: float(r[1:] @ r[:-1] / (r @ r))
su = np.r_[0.0, np.ones(100)]                       # 계단 입력. 표시 시간은 0~5초
step_true = simulate(TRUE, su)


def shape(t):
    """계단 응답의 정상 상태 값, 오버슈트(%), 극점"""
    s, g = simulate(t, np.r_[0.0, np.ones(400)]), t[2:4].sum() / (1 + t[:2].sum())
    return dict(gain=float(g), overshoot=float((s.max() / g - 1) * 100), poles=[[z.real, z.imag] for z in np.roots(np.r_[1, t[:2]])])


NOISE = {"white": lambda s: noise(s, N, a), "arx": lambda s: noise(s, N), "armax": lambda s: noise(s, N, [1, -0.8]), "ar1": lambda s: color_noise(s, N)}
R = dict(true=L(TRUE), true_shape=shape(TRUE), true_step=L(step_true), step_t=L(np.arange(101) * p["Ts_s"]), clean_std=float(y0.std()), noise={})
for g, kinds in (("white", ("ARX", "OE")), ("arx", ("ARX", "OE")), ("armax", ("OE",)), ("ar1", ("OE",))):
    data, d = [y0 + NOISE[g](S0 + i) for i in range(REP)], {}
    for k in kinds:
        O = [estimate(k, u, y) for y in data]
        T = np.array([o[0] for o in O])
        E = [prediction_error(k, t, u, y) for t, y in zip(T, data)]
        W = [(y - simulate(t, u))[2:] for t, y in zip(T, data)]        # 시뮬레이션 오차
        S = np.array([simulate(t, su) for t in T])
        sd, ac = T.std(0, ddof=1), [lag1(r) for r in E]
        d[k] = dict(one=L(T[0]), one_shape=shape(T[0]), one_pe_rms=rms(E[0]), one_sim_rms=rms(W[0]), one_lag1=ac[0], one_step=L(S[0]),
                    bias=L(T.mean(0) - TRUE), std=L(sd), se=L(sd / np.sqrt(REP)), evals_mean=float(np.mean([o[1] for o in O])),
                    pe_rms_mean=float(np.mean([rms(r) for r in E])), sim_rms_mean=float(np.mean([rms(r) for r in W])),
                    sim_rms_range=[min(map(rms, W)), max(map(rms, W))], pe_rms_range=[min(map(rms, E)), max(map(rms, E))],
                    lag1_mean=float(np.mean(ac)), lag1_range=[min(ac), max(ac)], step_rmse=rms(S - step_true),
                    step_p5=L(np.percentile(S, 5, axis=0)), step_p95=L(np.percentile(S, 95, axis=0)))
        q = d[k]
        print(f"[{g}] {k:3s} 한 번 {np.round(q['one'], 4)} 예측 오차 RMS {q['one_pe_rms']:.4f} 시뮬레이션 오차 RMS {q['one_sim_rms']:.4f}")
        print(f"   오버슈트 {q['one_shape']['overshoot']:.1f}% 정상 상태 값 {q['one_shape']['gain']:.3f}")
        print(f"   500번 편향 {np.round(q['bias'], 5)} 표준편차 {np.round(q['std'], 4)} 표준오차 {np.round(q['se'], 5)}")
        print(f"   평균: 예측 오차 RMS {q['pe_rms_mean']:.4f} 시뮬레이션 오차 RMS {q['sim_rms_mean']:.4f} 이웃 상관 {q['lag1_mean']:.3f} 범위 {np.round(q['lag1_range'], 3)} 계산 횟수 {q['evals_mean']:.1f} 계단 응답 RMS {q['step_rmse']:.4f}")
        if k == "OE" and g in ("white", "arx"):     # 본문 코드와 같은 값인지, 참 계수에서 시작해도 같은 곳에 닿는지
            c0 = np.array([r @ r for r in E])
            Z = np.array([estimate(k, u, y, start=TRUE)[0] for y in data])
            c1 = np.array([rms(prediction_error(k, t, u, y)) ** 2 * (N - 2) for t, y in zip(Z, data)])
            q.update(body_code_gap=float(np.abs(np.array([fit_oe(u, y) for y in data[:20]]) - T[:20]).max()),
                     start_coef_gap=float(np.abs(Z - T).max()), start_cost_drop=float((1 - c1 / c0).max()))
            print(f"   본문 코드와의 차이 {q['body_code_gap']:.1e}, 참 계수에서 시작: 계수 차이 최대 {q['start_coef_gap']:.1e}, 제곱합 감소율 최대 {q['start_cost_drop']:.1e}")
        q["_sim"] = np.array([rms(w) for w in W])
    if len(kinds) == 2:                             # 같은 데이터에서 시뮬레이션 오차 RMS의 비
        c = d["ARX"]["_sim"] / d["OE"]["_sim"]
        d["sim_ratio"] = dict(mean=float(c.mean()), min=float(c.min()), max=float(c.max()))
        print(f"[{g}] 시뮬레이션 오차 RMS의 비 ARX ÷ OE: 평균 {c.mean():.3f}, 범위 {c.min():.3f}~{c.max():.3f}")
    for k in kinds:
        del d[k]["_sim"]
    R["noise"][g] = d

# 데이터 한 벌(seed 5000)에서 과거의 시뮬레이션 출력으로 다음 값을 계산. f1을 0.001 키우면 과거의 시뮬레이션 출력도 바뀐다
y, t = y0 + NOISE["white"](S0), np.array(R["noise"]["white"]["OE"]["one"])
x, x2 = simulate(t, u), simulate(t + [0.001, 0, 0, 0], u)
R["rows"] = []
for k in (30, 31, 32):
    past, inp = float(-t[0] * x[k - 1] - t[1] * x[k - 2]), float(t[2] * u[k - 1] + t[3] * u[k - 2])
    v = past + inp
    assert abs(v - x[k]) < 1e-12
    R["rows"].append(dict(k=k, past_term=past, input_term=inp, u1=float(u[k - 1]), u2=float(u[k - 2]), x1=float(x[k - 1]), x2=float(x[k - 2]), x=v, y=float(y[k]), err=float(y[k] - v), x1_f1_plus=float(x2[k - 1]), y1=float(y[k - 1])))
    print({n: round(z, 4) for n, z in R["rows"][-1].items()})

# ARX 편향의 이론값: 식에 남는 항 e + a1 e[k-1] + a2 e[k-2]와 -y[k-1], -y[k-2]의 상관에서 나온다
P = regressors(u, y0)[0]
Rm = P.T @ P / len(P) + np.diag([V_STD**2, V_STD**2, 0, 0])
r = np.array([-TRUE[0], -TRUE[1], 0, 0]) * V_STD**2
R["arx_bias_theory"] = dict(corr=L(r), bias=L(np.linalg.solve(Rm, r)))
print("백색 측정 잡음에서 ARX 편향의 이론값", np.round(R["arx_bias_theory"]["bias"], 4), "상관", np.round(r, 5))
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1)
