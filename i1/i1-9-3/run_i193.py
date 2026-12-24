"""I1-9.3 전체 계산. 피드백이 걸린 데이터 500벌(seed 5000~5499)에서 직접 OE, 직접 ARX, 간접법(OE, Kp를 1, 1.1, 0.9로 둔 경우)을 비교한다."""
import json
import numpy as np
from i1_arx import N, TRUE, Ts, e_std, least_squares, noise, prbs_input
from i1_models import estimate
from i1_closed import KP, closed_loop, indirect, reference
from indirect_i193 import gain, indirect_from

L = lambda x: np.asarray(x, float).tolist()
SEEDS = range(5000, 5500)
KPS = {"indirect": 1.0, "indirect_kp_1_1": 1.1, "indirect_kp_0_9": 0.9}     # 간접법에서 쓰는 Kp(참값은 1)


def physical(t):
    """고유 진동수, 감쇠비, 정상상태 이득. 극점이 실수 둘이면 감쇠비는 1로 나온다"""
    p = np.log(np.roots([1, t[0], t[1]]).astype(complex)[0]) / Ts
    return np.array([abs(p), -p.real / abs(p), gain(t)])


def stats(T, true):
    T = np.asarray(T); m, s = T.mean(0), T.std(0, ddof=1)
    return {"mean": L(m), "std": L(s), "bias": L(m - true), "bias_over_std": L((m - true) / s),
            "standard_error": L(s / np.sqrt(len(T))), "bias_over_standard_error": L((m - true) / (s / np.sqrt(len(T)))),
            "min": L(T.min(0)), "max": L(T.max(0)), "count_above_true": L(np.sum(T > true, 0))}


r = reference()
CL_TRUE = np.array([TRUE[0] + KP * TRUE[2], TRUE[1] + KP * TRUE[3], KP * TRUE[2], KP * TRUE[3]])   # f1, f2, c1, c2
K, corr_uv, corr_rv = {}, [], []
for sd in SEEDS:
    v = noise(sd, N)
    u, y = closed_loop(r, v)
    corr_uv.append(np.corrcoef(u, v)[0, 1]); corr_rv.append(np.corrcoef(r, v)[0, 1])
    cl = estimate("OE", r, y)[0]                          # r에서 y까지의 OE 모델 f1, f2, c1, c2
    rows = {"direct_oe": estimate("OE", u, y)[0], "direct_arx": least_squares(u, y), "closed_loop_oe": cl}
    for name, kp in KPS.items():
        rows[name] = np.array([cl[0] - cl[2], cl[1] - cl[3], cl[2] / kp, cl[3] / kp])
    if sd == 5000:                                        # i1_closed.indirect, 본문 코드의 함수와 같은 값인지 확인
        assert all(np.array_equal(rows[n], indirect(r, y, kp)) for n, kp in KPS.items())
        assert np.array_equal(rows["indirect"], indirect_from(r, y, KP))
    for k, t in rows.items():
        K.setdefault(k, []).append(t)

R = {"seeds": [SEEDS[0], SEEDS[-1]], "sets": len(SEEDS), "true": L(TRUE), "closed_loop_true_f1_f2_c1_c2": L(CL_TRUE),
     "true_physical": L(physical(TRUE)), "e_std": float(e_std((1.0,))),
     "closed_loop_poles_abs": L(np.abs(np.roots(np.r_[1.0, CL_TRUE[:2]]))), "plant_poles_abs": L(np.abs(np.roots([1, TRUE[0], TRUE[1]]))),
     "corr_u_v_same_time": {"mean": float(np.mean(corr_uv)), "std": float(np.std(corr_uv, ddof=1))},
     "corr_r_v_same_time": {"mean": float(np.mean(corr_rv)), "std": float(np.std(corr_rv, ddof=1))}}
for k, T in K.items():
    T = np.array(T)
    if k == "closed_loop_oe":
        R[k] = {"coef": stats(T, CL_TRUE), "seed5000": L(T[0])}
        continue
    F = np.array([physical(t) for t in T]); g = F[:, 2]
    R[k] = {"coef": stats(T, TRUE), "physical": stats(F, physical(TRUE)), "seed5000": L(T[0]), "seed5000_physical": L(F[0]),
            "real_pole_sets": int(sum(np.isreal(np.roots([1, t[0], t[1]])).all() for t in T)),
            "gain_within_10pct": int(np.sum(np.abs(g - 1) <= 0.1)), "gain_below_1": int(np.sum(g < 1))}
G = {k: np.array([gain(t) for t in K[k]]) for k in KPS}
R["kp_error_check"] = {"a_max_difference": float(max(np.max(np.abs(np.array(K[k])[:, :2] - np.array(K["indirect"])[:, :2])) for k in KPS)),
                       "gain_times_kp_max_difference": float(max(np.max(np.abs(G[k] * kp - G["indirect"])) for k, kp in KPS.items()))}
R["per_set"] = {"gain": {k: L([gain(t) for t in K[k]]) for k in ("direct_oe", "direct_arx", *KPS)},     # 그림용
                "b1": {k: L(np.array(K[k])[:, 2]) for k in ("direct_oe", "direct_arx", "indirect")}}
R["std_ratio_indirect_over_direct_arx"] = L(np.array(R["indirect"]["coef"]["std"]) / np.array(R["direct_arx"]["coef"]["std"]))
R["gain_std_ratio_indirect_over_direct_arx"] = R["indirect"]["physical"]["std"][2] / R["direct_arx"]["physical"]["std"][2]

# 연습문제: 기준 신호의 크기를 0.3에서 1로 키운 r = PRBS로 같은 500벌을 계산한다
r1, X = prbs_input(), {}
for sd in SEEDS:
    v = noise(sd, N)
    u, y = closed_loop(r1, v)
    for k, t in (("direct_oe", estimate("OE", u, y)[0]), ("direct_arx", least_squares(u, y)), ("indirect", indirect(r1, y))):
        X.setdefault(k, []).append(t)
R["exercise_r_amplitude_1"] = {k: {"coef": stats(T, TRUE), "gain": stats([gain(t) for t in T], 1.0)} for k, T in X.items()}

for k, x in R.items():
    if k == "exercise_r_amplitude_1":
        for m, z in x.items():
            print(k, m, "치우침", np.round(z["coef"]["bias"], 4).tolist(), "표준편차", np.round(z["coef"]["std"], 4).tolist(),
                  "이득 평균", round(z["gain"]["mean"], 4), "표준편차", round(z["gain"]["std"], 4))
    elif isinstance(x, dict) and "coef" in x:
        c = x["coef"]
        print(k, "평균", np.round(c["mean"], 5).tolist(), "치우침", np.round(c["bias"], 4).tolist(), "표준편차", np.round(c["std"], 4).tolist(),
              "참값보다 큰 벌", c["count_above_true"])
        if "physical" in x:
            p = x["physical"]
            print("   이득 평균", round(p["mean"][2], 4), "표준편차", round(p["std"][2], 4), "범위", round(p["min"][2], 4), "~", round(p["max"][2], 4),
                  "| 1에서 ±0.1 안", x["gain_within_10pct"], "1보다 작음", x["gain_below_1"], "| 실수 극점", x["real_pole_sets"])
    elif k != "per_set":
        print(k, x)
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)