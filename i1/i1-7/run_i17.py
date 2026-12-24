"""I1-7 전체 계산. 잔차 그림의 네 가지 모양을 데이터 한 벌과 500벌에서 숫자로 확인한다."""
import json
import numpy as np
from scipy.signal import lfilter
from i1_arx import N, TRUE, a, clean_output, e_std, noise, prbs_input
from i1_models import simulate
from residual_i17 import residual, summary

REP, HALF = 500, 255                            # 잔차 506개의 뒤쪽 절반은 k = 255부터
OFFSET, SPIKE, SCALE = 0.3, 0.15, 2.0
L = lambda x: np.asarray(x, float).tolist()
rms = lambda r: float(np.sqrt(np.mean(np.square(r))))
u = prbs_input(); y0 = clean_output(u)
step = np.r_[0.0, np.ones(100)]; ref = simulate(TRUE, step)          # 0~5초의 계단 응답


def step_error(t):
    return rms(lfilter(np.r_[0, t[2:]], np.r_[1, t[:2]], step) - ref)


def louder_noise(seed):
    """noise(seed, N)과 같은 난수를 쓰되 k = 255부터 백색잡음 e를 2배로 키운다"""
    e = np.random.default_rng(seed).normal(0, e_std([1.0]), N + 500)
    e[500 + HALF:] *= SCALE
    return lfilter([1.0], a, e)[500:]


def spike(seed):
    v = noise(seed, N); v[300] += SPIKE
    return v


CASES = {"order2": (2, lambda s: noise(s, N)), "order1": (1, lambda s: noise(s, N)),
         "offset": (2, lambda s: noise(s, N) + OFFSET), "louder": (2, louder_noise), "spike": (2, spike),
         "white": (2, lambda s: noise(s, N, a))}
M = N - 2                                       # 잔차의 개수 506
LIMIT = dict(sign_percent=float(100 / np.sqrt(M - 1)), mean_over_rms=float(2 / np.sqrt(M)),
             half_ratio=float(np.exp(2 / np.sqrt(M / 2))), max_over_rms=4.0)


def measures(r):
    return dict(rms=rms(r), sign=float(summary(r)[1]), run=int(summary(r)[2]), mean=float(r.mean()),
                half_ratio=rms(r[M // 2:]) / rms(r[:M // 2]), max=float(np.abs(r).max()))


def checks(q):
    """치우침, 같은 부호의 이어짐, 흩어짐의 변화, 혼자 튀는 값의 순서"""
    h = max(q["half_ratio"], 1 / q["half_ratio"])
    return [abs(q["mean"]) > LIMIT["mean_over_rms"] * q["rms"], abs(q["sign"] - 50) > LIMIT["sign_percent"],
            h > LIMIT["half_ratio"], q["max"] > LIMIT["max_over_rms"] * q["rms"]]


R = {"residuals": M, "limit": LIMIT, "one": {}, "repeat": {}}
for c, (n, make) in CASES.items():
    Q, F, S = [], [], []
    for i in range(REP):
        y = y0 + make(5000 + i)
        t, r = residual(n, u, y)
        q = measures(r); Q.append(q); F.append(checks(q))
        if n == 2:
            S.append(step_error(t))
        if i == 0:
            R["one"][c] = dict(q, coef=L(t), checks=[bool(x) for x in F[0]], residual=L(r),
                               half_rms=[rms(r[:M // 2]), rms(r[M // 2:])], **({"step_error": S[0]} if n == 2 else {}))
    F = np.array(F)
    R["repeat"][c] = dict(count=F.sum(0).tolist(), any=int(F.any(1).sum()), none=int((~F.any(1)).sum()),
                          **{k: dict(mean=float(np.mean([q[k] for q in Q])), min=float(min(q[k] for q in Q)),
                                     max=float(max(q[k] for q in Q))) for k in Q[0]},
                          **({"step_error_median": float(np.median(S))} if S else {}))
    print(f"[{c}] 한 벌", {k: round(v, 4) for k, v in R["one"][c].items() if isinstance(v, (int, float))})
    print("  계수", np.round(R["one"][c]["coef"], 4), " 앞뒤 절반의 RMS", np.round(R["one"][c]["half_rms"], 4))
    print("  500벌에서 걸린 수(치우침, 부호, 흩어짐, 튀는 값)", R["repeat"][c]["count"], "하나라도", R["repeat"][c]["any"])
    for k in ("rms", "sign", "run", "mean", "half_ratio"):
        print("  ", k, {j: round(v, 4) for j, v in R["repeat"][c][k].items()})
    print("   계단 응답 오차의 중앙값", R["repeat"][c].get("step_error_median"))

y = y0 + noise(5000, N)
# 1차 모델의 잔차와 직전 출력의 변화
t1, r1 = residual(1, u, y); dy = y[1:-1] - y[:-2]
R["order1_reason"] = dict(coef_y1=float(t1[0] - TRUE[0]), coef_y2=float(-TRUE[1]), coef_u1=float(TRUE[2] - t1[1]),
                          coef_u2=float(TRUE[3]), same_sign_percent=float(100 * np.mean((r1 > 0) == (dy > 0))))
# 튄 측정값: 더한 값 x (1, a1, a2) + 원래 데이터에 같은 계수를 쓴 잔차
ys = y.copy(); ys[300] += SPIKE
ts, rs = residual(2, u, ys)
base = y[2:] + ts[0] * y[1:-1] + ts[1] * y[:-2] - ts[2] * u[1:-1] - ts[3] * u[:-2]
keep = np.setdiff1d(np.arange(M), [298, 299, 300])
P = np.column_stack([-ys[1:-1], -ys[:-2], u[1:-1], u[:-2]])
td = np.linalg.lstsq(P[keep], ys[2:][keep], rcond=None)[0]
R["spike_detail"] = dict(added=L(SPIKE * np.r_[1, ts[:2]]), base=L(base[298:301]), total=L(rs[298:301]),
                         max_other=float(np.abs(rs[keep]).max()), dropped_coef=L(td),
                         dropped_rms=rms(ys[2:][keep] - P[keep] @ td), original_rms_same_rows=rms(residual(2, u, y)[1][keep]))
# 500벌에서 k = 300, 301, 302의 식을 빼고 다시 확인한 결과
F = []
for i in range(REP):
    ys = y0 + spike(5000 + i)
    P = np.column_stack([-ys[1:-1], -ys[:-2], u[1:-1], u[:-2]])[keep]; Y = ys[2:][keep]
    r = Y - P @ np.linalg.lstsq(P, Y, rcond=None)[0]; F.append(checks(measures(r)))
R["spike_detail"]["dropped_count"] = np.array(F).sum(0).tolist()
# 오프셋: 모델에 상수항이 없어 잔차에 남는 값, 입력과 출력의 평균을 뺀 결과
to = np.array(R["one"]["offset"]["coef"])
D = []
for i in range(REP):
    yo = y0 + noise(5000 + i, N) + OFFSET
    t, r = residual(2, u - u.mean(), yo - yo.mean()); D.append((step_error(t), *checks(measures(r))))
    if i == 0:
        one = dict(mean=float(r.mean()), coef=L(t), step_error=step_error(t))
D = np.array(D)
R["offset_detail"] = dict(left_constant=float(OFFSET * (1 + to[0] + to[1])), demeaned_one=one,
                          demeaned_step_error_median=float(np.median(D[:, 0])), demeaned_count=D[:, 1:].sum(0).astype(int).tolist())
for k in ("limit", "order1_reason", "spike_detail", "offset_detail"):
    print(k, R[k])
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
