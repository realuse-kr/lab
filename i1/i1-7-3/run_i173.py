"""I1-7.3 전체 계산. 잔차와 입력의 상호상관, 보정한 한계, 판정을 500벌씩 계산한다."""
import json
import numpy as np
from i1_arx import N, TRUE, a, clean_output, least_squares, noise, prbs_input
from i1_models import estimate, prediction_error
from xcorr_i173 import arx_residual, corr, cross_check

REP = 500
L = lambda x: np.asarray(x, float).tolist()
u = prbs_input(); y0 = clean_output(u)
late = np.r_[np.full(2, u[0]), u[:-2]]                             # 두 샘플 늦은 입력


def arx_four_inputs(u, y):
    """과거 출력 2개와 u[k-1]~u[k-4]를 쓰는 ARX 모델. k = 4부터"""
    k = np.arange(4, N)
    P = np.column_stack([-y[k - 1], -y[k - 2]] + [u[k - m] for m in range(1, 5)])
    return y[k] - P @ np.linalg.lstsq(P, y[k], rcond=None)[0]


def oe(u_model, y):
    return prediction_error("OE", estimate("OE", u_model, y)[0], u_model, y)


def oe_late(y):
    """시작값 두 가지로 추정해 잔차 제곱합이 작은 쪽을 쓴다"""
    c = [prediction_error("OE", estimate("OE", late, y, start=s)[0], late, y) for s in (None, TRUE)]
    return min(c, key=lambda e: e @ e)


arx_noise = lambda s: noise(s, N)
white_noise = lambda s: noise(s, N, a)
CASES = {
    "arx_ARX": (arx_noise, lambda y: arx_residual(u, y, 1)),
    "arx_ARX_late2": (arx_noise, lambda y: arx_residual(u, y, 3)),
    "arx_OE": (arx_noise, lambda y: oe(u, y)),
    "arx_ARX_u1_to_u4": (arx_noise, lambda y: arx_four_inputs(u, y)),
    "arx_OE_late2": (arx_noise, oe_late),
    "white_ARX": (white_noise, lambda y: arx_residual(u, y, 1)),
    "white_ARX_true": (white_noise, lambda y: prediction_error("ARX", TRUE, u, y)),
    "white_OE": (white_noise, lambda y: oe(u, y)),
}


def judge(size, limit):
    return bool(np.sum(size > limit) >= 4 or size.max() > 2 * limit)


R = {"input_autocorrelation_1_to_5": L(corr(u[2:], u[2:])[1:6]), "input_equal_neighbors": int(np.sum(u[1:] == u[:-1])), "input_pairs": N - 1,
     "cases": {}}
for name, (make, residual) in CASES.items():
    X, W, auto, wide, plain, out = [], [], 0, 0, 0, []
    for i in range(REP):
        e = residual(y0 + make(5000 + i))
        r, limit, outside, left = cross_check(e, u)
        base, re = float(1.96 / np.sqrt(len(e))), corr(e, e)
        X.append(r); W.append(limit); out.append(outside)
        wide += left; plain += judge(np.abs(r[1:]), base); auto += judge(np.abs(re[1:]), base)
        if i == 0:
            m1 = e[max(1 - N + len(e), 0):] @ u[max(N - len(e) - 1, 0):N - 1]
            one = dict(residuals=len(e), sum_eps_u1=float(m1), sum_eps2=float(e @ e), r=L(r), limit_plain=base, limit_adjusted=limit, s=len(e) * (limit / 1.96) ** 2, outside=outside, left=left,
                       auto_outside=int(np.sum(np.abs(re[1:]) > base)), auto_1_to_3=L(re[1:4]), rms=float(np.sqrt(np.mean(e**2))))
    X, W = np.array(X), np.array(W)
    R["cases"][name] = c = dict(one=one, mean_r=L(X.mean(0)), cross_left_adjusted=wide, cross_left_plain=plain, auto_left=auto,
        outside_mean=float(np.mean(out)), outside_total=int(np.sum(out)), limit_adjusted_mean=float(W.mean()), limit_adjusted_range=[float(W.min()), float(W.max())],
        std196_mean=float(1.96 * X[:, 1:].std(0).mean()), lag0_outside=int(np.sum(np.abs(X[:, 0]) > W)),
        lag1_min=float(X[:, 1].min()), lag2_min=float(X[:, 2].min()))
    print(f"{name}: 상호상관 {wide}벌(보정하지 않으면 {plain}벌), 자기상관 {auto}벌, 한계 밖 평균 {np.mean(out):.3f}개")
    print("   ", {k: v for k, v in c.items() if k not in ("one", "mean_r")})
    print("    seed 5000:", {k: v for k, v in one.items() if k != "r"}, "r[0]~r[25]", np.round(one["r"], 3).tolist())

# 백색잡음 데이터에서 2차 ARX 모델의 계수가 치우친 정도
T = np.array([least_squares(u, y0 + white_noise(5000 + i)) for i in range(REP)])
R["white_ARX_coefficients"] = {"true": L(TRUE), "mean": L(T.mean(0)), "std": L(T.std(0, ddof=1))}
# 추정을 하지 않은 출력 잡음 자체와 입력의 상호상관: 보정한 한계의 점검
c = [cross_check(arx_noise(5000 + i)[2:], u) for i in range(REP)]
R["arx_noise_only"] = {"outside_mean": float(np.mean([q[2] for q in c])), "left": int(sum(q[3] for q in c)),
                       "limit_mean": float(np.mean([q[1] for q in c])), "std196_mean": float(1.96 * np.std([q[0][1:] for q in c], axis=0).mean())}
# 같은 PRBS를 1샘플씩만 유지한 508샘플에서 두 샘플 늦은 ARX 모델
u1 = np.tile(u[::4], 4); y1 = clean_output(u1)
X = np.array([cross_check(arx_residual(u1, y1 + arx_noise(5000 + i), 3), u1)[0] for i in range(REP)])
R["hold1_ARX_late2"] = {"input_autocorrelation_1_to_3": L(corr(u1[4:], u1[4:])[1:4]), "one_r0_to_r6": L(X[0, :7]), "mean_r0_to_r6": L(X.mean(0)[:7])}
# 연습문제: 입력 지연을 세 샘플 늦게 잡은 2차 ARX 모델
r, limit, outside, left = cross_check(arx_residual(u, y0 + arx_noise(5000), 4), u)
R["exercise"] = {"r": L(r), "limit_adjusted": limit, "outside": outside, "left": left}
for k in R:
    if k != "cases":
        print(k, R[k])
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
