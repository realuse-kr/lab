"""I1-7.4 전체 계산. 모델 다섯 개를 500벌씩 검사하고 검증 데이터와 계단 응답으로 비교한다."""
import json
import numpy as np
from i1_arx import N, TRUE, a as a_true, clean_output, noise, prbs_input
from i1_orders import random_input
from check_i174 import autocorrelation, check, read
from models_i174 import MODELS, errors, first_input_delay, fit, step_response

REP, KEY = 500, ["base", "order1", "late", "oe", "order10"]
READ = ["차수", "입력 지연", "잡음 모델", "남은 규칙 없음"]
L = lambda x: np.asarray(x, float).tolist()
rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
u, uv = prbs_input(), random_input(2, N)
y0, yv = clean_output(u), clean_output(uv)
true_step = step_response((2, 2, 1), TRUE)


def repeat(first_seed, compare=True):
    out = {k: [] for k in KEY}
    for i in range(REP):
        y, yy = y0 + noise(first_seed + i, N), yv + noise(6000 + i, N)
        for key, order in zip(KEY, MODELS.values()):
            theta, eps, start = fit(order, u, y)
            auto, cross, limit, wide, a, c = check(eps, start, u)
            d = dict(n=len(eps), limit=limit, wide=float(wide), auto=auto, cross=cross, a=a, c=c,
                     read=read(a, c, cross, first_input_delay(order)))
            if compare:
                s = step_response(order, theta)
                d.update(val=rms(errors(order, theta, uv, yy)), step=s, step_error=rms(s - true_step))
            out[key].append(d)
    return out


def counts(rows):
    a, c = (np.array([d[k] for d in rows]) for k in "ac")
    return dict(auto=int(a.sum()), cross=int(c.sum()), either=int((a | c).sum()), both=int((a & c).sum()),
                read={r: sum(d["read"] == r for d in rows) for r in READ})


R = {"true_step": L(true_step), "input_autocorrelation_1to4": L(autocorrelation(u[2:], 4)), "models": {}}
D = repeat(5000)
base_val, base_step = (np.array([d[k] for d in D["base"]]) for k in ("val", "step_error"))
oe_step = np.array([d["step_error"] for d in D["oe"]])
for key, name in zip(KEY, MODELS):
    rows = D[key]
    g = lambda k: np.array([d[k] for d in rows])
    A, X, lim, W = np.abs(g("auto")), np.abs(g("cross")), g("limit"), g("wide")
    out = (X[:, 1:] > W[:, None]).sum(1)
    top = np.bincount(X.argmax(1), minlength=26)
    one = rows[0]
    R["models"][key] = dict(
        name=name, residuals=one["n"], limit=one["limit"], **counts(rows),
        one=dict(auto=L(one["auto"]), cross=L(one["cross"]), wide=one["wide"], auto_left=one["a"], cross_left=one["c"],
                 cross_outside=int(out[0]), step=L(one["step"]), val=one["val"], step_error=one["step_error"]),
        mean_auto=L(g("auto").mean(0)), mean_cross=L(g("cross").mean(0)), wide_mean=float(W.mean()),
        auto_outside_mean=float((A > lim[:, None]).sum(1).mean()), auto_double=int((A.max(1) > 2 * lim).sum()),
        auto_lag4_double=int((A[:, 3] > 2 * lim).sum()),
        cross_outside_median=float(np.median(out)), cross_outside_min=int(out.min()), cross_outside_max=int(out.max()),
        largest_lag={int(m): int(top[m]) for m in np.flatnonzero(top)},
        val_median=float(np.median(g("val"))), val_ratio_median=float(np.median(g("val") / base_val)),
        val_ratio_range=[float((g("val") / base_val).min()), float((g("val") / base_val).max())],
        val_worse=int((g("val") > base_val).sum()), step_median=float(np.median(g("step_error"))),
        step_worse=int((g("step_error") > base_step).sum()), step_worse_than_oe=int((g("step_error") > oe_step).sum()),
        step_final_median=float(np.median(g("step")[:, -1])))
R["new_500"] = {k: counts(v) for k, v in repeat(7000, compare=False).items()}      # 읽는 표를 만들 때 쓰지 않은 데이터

# 출력 잡음을 백색잡음으로 바꾸면 차수와 입력 지연이 맞는 기준 모델을 어떻게 읽는가
rows = []
for i in range(REP):
    _, eps, start = fit((2, 2, 1), u, y0 + noise(5000 + i, N, a_true))
    auto, cross, _, _, a, c = check(eps, start, u)
    rows.append(dict(a=a, c=c, read=read(a, c, cross, 1)))
R["white_noise_base"] = counts(rows)

# 입력을 샘플마다 새로 뽑으면(4샘플 유지 없음) 늦은 입력 지연 모델의 지연 0은 어떻게 되는가
w = np.random.default_rng(3).choice([-1.0, 1.0], N)
yw = clean_output(w)
X = []
for i in range(REP):
    _, eps, start = fit((2, 2, 2), w, yw + noise(5000 + i, N))
    X.append(check(eps, start, w)[1])
R["late_no_hold_mean_cross_0to3"] = L(np.mean(X, 0)[:4])

json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for key, d in R["models"].items():
    print(f"{d['name']}: 잔차 {d['residuals']}개, 한계 ±{d['limit']:.4f}, 넓힌 한계(첫 벌) ±{d['one']['wide']:.4f}")
    print(f"  규칙이 남음: 자기상관 {d['auto']}벌, 상호상관 {d['cross']}벌, 둘 중 하나 {d['either']}벌, 둘 다 {d['both']}벌")
    print(f"  읽은 결과: {d['read']}")
    print(f"  상호상관이 가장 큰 지연과 벌 수: {d['largest_lag']}")
    print(f"  한계 밖 상호상관: 중앙값 {d['cross_outside_median']:.0f}개({d['cross_outside_min']}~{d['cross_outside_max']})")
    print(f"  평균 자기상관 지연 1~5: {np.round(d['mean_auto'][:5], 3)}, 한계의 2배 초과 {d['auto_double']}벌(지연 4에서 {d['auto_lag4_double']}벌)")
    print(f"  검증 오차 RMS: 중앙값 {d['val_median']:.4f}, 기준 대비 비의 중앙값 {d['val_ratio_median']:.3f}, 기준보다 큼 {d['val_worse']}벌")
    print(f"  계단 응답 오차: 중앙값 {d['step_median']:.4f}, 기준보다 큼 {d['step_worse']}벌, ③보다 큼 {d['step_worse_than_oe']}벌, 끝값의 중앙값 {d['step_final_median']:.3f}")
print("새 500벌:", {R["models"][k]["name"]: d for k, d in R["new_500"].items()})
print("백색잡음을 더한 데이터의 기준 모델:", R["white_noise_base"])
print("입력의 자기상관 지연 1~4:", np.round(R["input_autocorrelation_1to4"], 3))
print("입력을 유지하지 않을 때 ②의 평균 상호상관 지연 0~3:", np.round(R["late_no_hold_mean_cross_0to3"], 3))
