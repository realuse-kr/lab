"""I1-9.2 전체 계산. 데이터 500벌에서 피드백 유무별 ARX·OE 추정값, 원인 확인 계산, 계단 응답, 연습문제의 정답.
output.txt와 results.json을 쓴다."""
import contextlib, io, json
import numpy as np
from scipy.optimize import least_squares as minimize_squares
from scipy.signal import lfilter
from i1_arx import N, TRUE, Ts, a, clean_output, e_std, least_squares, noise, prbs_input, regressors
from i1_models import estimate, simulate, stable
from i1_closed import KP, closed_loop, reference
from est_i192 import gain, one_set, report

L = lambda x: np.asarray(x, float).tolist()
SEEDS = range(5000, 5500)
ROWS = ("arx_open", "arx_closed", "oe_open", "oe_closed")


def physical(t):
    """고유 진동수, 감쇠비, 정상상태 이득. 극점 z를 ln(z)/Ts로 바꾼다(총괄 기준 계산과 같은 식)"""
    p = np.log(np.roots([1, t[0], t[1]]).astype(complex)[0]) / Ts
    return np.array([abs(p), -p.real / abs(p), gain(t)])


def complex_poles(t):
    return bool(np.all(np.abs(np.roots([1, t[0], t[1]]).imag) > 0))


def stats(T, true):
    T = np.asarray(T); m, s = T.mean(0), T.std(0, ddof=1)
    return {"mean": L(m), "std": L(s), "bias": L(m - true), "bias_over_std": L((m - true) / s), "min": L(T.min(0)), "max": L(T.max(0))}


def oe_from(u, y, k0):
    """i1_models.estimate("OE")와 같은 계산이되 k = k0부터의 예측 오차만 쓴다(시작 상태의 영향 확인용)"""
    def f(x):
        if not stable(x):
            return np.full(len(y) - k0, 1e3)
        return (y - simulate(x, u))[k0:]
    lim = np.full(4, np.inf)
    return minimize_squares(f, least_squares(u, y), bounds=(-lim, lim), x_scale=np.r_[1, 1, 0.1, 0.1]).x


r = reference(); clean = clean_output(r)
K = {k: [] for k in ROWS}; K62 = []
M = {"closed_u1_v": [], "closed_u2_v": [], "open_u1_v": [], "open_u2_v": [], "e_reg": [], "eq_gap": [], "noise_part_gap": [], "start_gap": [], "start_gap_k62": [], "v_lag1_corr": []}
u_r, y_r = closed_loop(r, np.zeros(N))                  # 같은 r에 v = 0: 기준 신호가 만든 부분
for sd in SEEDS:
    v = noise(sd, N); uc, yc = closed_loop(r, v); yo = clean + v
    for k, t in zip(ROWS, (least_squares(r, yo), least_squares(uc, yc), estimate("OE", r, yo)[0], estimate("OE", uc, yc)[0])):
        K[k].append(t)
    K62.append(oe_from(uc, yc, 62))
    # OE의 오차와 입력: 참 계수에서 OE의 오차는 v[k]이고, 계산하는 출력은 u[k-1], u[k-2]로 만든다
    M["closed_u1_v"].append(np.corrcoef(uc[1:-1], v[2:])[0, 1]); M["closed_u2_v"].append(np.corrcoef(uc[:-2], v[2:])[0, 1])
    M["v_lag1_corr"].append(np.corrcoef(v[1:], v[:-1])[0, 1])            # 이웃 샘플끼리의 상관계수
    M["open_u1_v"].append(np.corrcoef(r[1:-1], v[2:])[0, 1]); M["open_u2_v"].append(np.corrcoef(r[:-2], v[2:])[0, 1])
    # ARX의 식 오차: 참 계수를 넣으면 e[k] = v[k] + a1 v[k-1] + a2 v[k-2]
    P, Y = regressors(uc, yc); e = Y - P @ TRUE
    M["eq_gap"].append(np.max(np.abs(e - (v[2:] + a[1] * v[1:-1] + a[2] * v[:-2]))))
    M["e_reg"].append([np.corrcoef(P[:, j], e)[0, 1] for j in range(4)])
    # 잡음이 만든 부분끼리의 관계: y - y_r = -(u - u_r)/Kp
    M["noise_part_gap"].append(np.max(np.abs((yc - y_r) + (uc - u_r) / KP)))
    # OE가 가정한 시작 상태(u[0] 유지)와 실제 시작 상태의 차이가 잡음 없는 출력에 남긴 크기
    gap = np.abs((yc - v) - simulate(TRUE, uc)); M["start_gap"].append(gap.max()); M["start_gap_k62"].append(gap[62:].max())

R = {"true": L(TRUE), "true_physical": L(physical(TRUE)), "seeds": [SEEDS[0], SEEDS[-1]], "reference_amplitude": 0.3, "kp": KP, "e_std": float(e_std((1.0,)))}
for k in ROWS:
    T = np.array(K[k]); F = np.array([physical(t) for t in T]); cx = np.array([complex_poles(t) for t in T])
    R[k] = {"coef": stats(T, TRUE), "physical": stats(F, physical(TRUE)), "complex_pole_sets": int(cx.sum()),
            "physical_complex_only": stats(F[cx], physical(TRUE)), "seed5000": L(T[0]), "seed5000_physical": L(F[0]),
            "gain_below_1": int(np.sum(F[:, 2] < 1)), "denominator_sum_std": float(np.std(T[:, 0] + T[:, 1], ddof=1)),
            "numerator_sum_std": float(np.std(T[:, 2] + T[:, 3], ddof=1))}
    K[k] = (T, F)
(Ao, _), (Ac, _), (To, Fo), (Tc, Fc) = (K[k] for k in ROWS)
R["estimates"] = {k: L(K[k][0]) for k in ROWS}                  # 벌마다의 추정값(그림용), seed 5000~5499 순서
R["oe_closed"]["count_vs_true"] = {"f1_above": int(np.sum(Tc[:, 0] > TRUE[0])), "f2_below": int(np.sum(Tc[:, 1] < TRUE[1])),
                                   "b1_below": int(np.sum(Tc[:, 2] < TRUE[2])), "b2_above": int(np.sum(Tc[:, 3] > TRUE[3])),
                                   "f1_above_and_b1_below": int(np.sum((Tc[:, 0] > TRUE[0]) & (Tc[:, 2] < TRUE[2]))), "b1_negative": int(np.sum(Tc[:, 2] < 0))}
R["oe_open"]["count_vs_true"] = {"f1_above": int(np.sum(To[:, 0] > TRUE[0])), "f2_below": int(np.sum(To[:, 1] < TRUE[1])),
                                 "b1_below": int(np.sum(To[:, 2] < TRUE[2])), "b2_above": int(np.sum(To[:, 3] > TRUE[3]))}
d = Ac - Ao
R["arx_paired"] = {"closed_minus_open_mean": L(d.mean(0)), "closed_minus_open_std": L(d.std(0, ddof=1)), "closed_minus_open_maxabs": L(np.abs(d).max(0))}
R["oe_paired"] = {"gain_error_larger_with_feedback": int(np.sum(np.abs(Fc[:, 2] - 1) > np.abs(Fo[:, 2] - 1)))}
Ga, Gc = np.array([gain(t) for t in Ao]), np.array([gain(t) for t in Ac])
R["oe_minus_arx_gain"] = {"open_mean": float(np.mean(Fo[:, 2] - Ga)), "closed_mean": float(np.mean(Fc[:, 2] - Gc)),
                          "open_over_0_1": int(np.sum(np.abs(Fo[:, 2] - Ga) > 0.1)), "closed_over_0_1": int(np.sum(np.abs(Fc[:, 2] - Gc) > 0.1))}
T62 = np.array(K62); R["oe_closed_from_k62"] = {"coef": stats(T62, TRUE), "gain_mean": float(np.mean([gain(t) for t in T62]))}
ms = lambda x: {"mean": L(np.mean(x, 0)), "std": L(np.std(x, 0, ddof=1)), "min": L(np.min(x, 0)), "max": L(np.max(x, 0))}
R["mechanism"] = {k: ms(np.array(x)) for k, x in M.items()}

# 0초에 입력을 0에서 1로 바꾼 계단 응답(시작 전 정지). k = 0~100, 0~5초
step = np.ones(101); R["step"] = {"t": L(np.arange(101) * Ts), "true": L(lfilter(np.r_[0, TRUE[2:]], np.r_[1, TRUE[:2]], step))}
for k, T in (("oe_open", To), ("oe_closed", Tc)):
    S = np.array([lfilter(np.r_[0, t[2:]], np.r_[1, t[:2]], step) for t in T])
    R["step"][k] = {f"p{q}": L(np.percentile(S, q, axis=0)) for q in (5, 50, 95)}

# 연습문제: 기준 신호의 크기를 1로 키운다
X = [one_set(sd, r_amp=1.0) for sd in SEEDS]
R["exercise_r_amp_1"] = {f"{kind}_{'closed' if c == '피드백 있음' else 'open'}": {"coef_bias": L(np.mean([x[kind, c] for x in X], 0) - TRUE),
                         "gain_mean": float(np.mean([gain(x[kind, c]) for x in X])), "seed5000": L(X[0][kind, c]), "seed5000_gain": float(gain(X[0][kind, c]))}
                         for kind in ("ARX", "OE") for c in ("피드백 없음", "피드백 있음")}

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    print("== python3 est_i192.py (seed 5000) ==")
    report()
    print("\n== run_i192.py: 500벌 (seed 5000~5499) ==")
    for k in ROWS:
        c, p, pc = R[k]["coef"], R[k]["physical"], R[k]["physical_complex_only"]
        print(f"{k}: 평균-참 {np.round(c['bias'], 4)} 표준편차 {np.round(c['std'], 4)}")
        print(f"   고유 진동수·감쇠비·이득 평균 {np.round(p['mean'], 4)} 표준편차 {np.round(p['std'], 4)}")
        print(f"   극점이 켤레 복소수인 {R[k]['complex_pole_sets']}벌의 평균 {np.round(pc['mean'], 4)}, 이득 1 미만 {R[k]['gain_below_1']}벌")
    print("OE 피드백 있음, 참 계수와 비교한 벌 수", R["oe_closed"]["count_vs_true"])
    print("ARX 있음 - 없음(같은 seed) 평균", np.round(d.mean(0), 5), "표준편차", np.round(d.std(0, ddof=1), 5))
    print("OE 이득의 오차가 피드백 있을 때 더 큰 벌 수", R["oe_paired"]["gain_error_larger_with_feedback"])
    print("OE 이득 - ARX 이득", {k: round(v, 4) for k, v in R["oe_minus_arx_gain"].items()})
    print("OE 피드백 있음, k = 62부터 추정: 평균-참", np.round(R["oe_closed_from_k62"]["coef"]["bias"], 4), "이득 평균", round(R["oe_closed_from_k62"]["gain_mean"], 4))
    for k, x in R["mechanism"].items():
        print(f"{k}: 평균 {np.round(x['mean'], 4)} 표준편차 {np.round(x['std'], 4)} 최대 {np.round(x['max'], 4)}")
    print("연습(기준 신호 크기 1):", {k: (np.round(x["coef_bias"], 4).tolist(), round(x["gain_mean"], 4)) for k, x in R["exercise_r_amp_1"].items()})
text = buf.getvalue(); print(text, end="")
open("output.txt", "w", encoding="utf-8").write(text)
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
