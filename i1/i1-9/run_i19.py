"""I1-9 전체 계산. 데이터 500벌의 같은 시각 상관계수, 잡음이 만든 부분의 비, 상관계수의 세 몫, 지연별 상관계수,
백색잡음으로 바꾼 확인 계산. results.json과 output.txt(본문 코드 출력 포함)를 쓴다. 실행: python3 run_i19.py"""
import contextlib, io, json
import numpy as np
from i1_arx import N, TRUE, V_STD, noise
from i1_closed import KP, closed_loop, reference
from corr_i19 import one_set

L = lambda x: np.asarray(x, float).tolist()
SEEDS = range(5000, 5500)
LAGS = np.arange(-10, 26)


def lagged(p, v):
    """m >= 0이면 p[k]와 v[k-m](과거의 v), m < 0이면 p[k]와 v[k+|m|](미래의 v)의 상관계수"""
    out = []
    for m in LAGS:
        x, w = (p[m:], v[:N - m]) if m >= 0 else (p[:N + m], v[-m:])
        out.append(np.corrcoef(x, w)[0, 1])
    return np.array(out)


def summary(x):
    x = np.asarray(x)
    return {"mean": L(x.mean(0)), "std": L(x.std(0, ddof=1)), "min": L(x.min(0)), "max": L(x.max(0))}


buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    print("$ python3 corr_i19.py")
    exec(open("corr_i19.py", encoding="utf-8").read(), {"__name__": "__main__"})
    print("$ python3 run_i19.py")
    r = reference()
    sets = [one_set(sd) for sd in SEEDS]
    key = lambda k: np.array([d[k] for d in sets])
    R = {"seeds": [SEEDS[0], SEEDS[-1]], "N": N, "kp": KP, "r_amp": float(np.max(np.abs(r))), "true": L(TRUE),
         "one": {k: (L(v) if isinstance(v, list) else float(v)) for k, v in sets[0].items()},
         "open": summary(key("open")), "closed": summary(key("closed")), "share": summary(key("share")),
         "parts": summary(key("parts")), "u_std": summary(key("u_std")), "v_std": summary(key("v_std")),
         "white_limit": 1.96 / np.sqrt(N), "one_over_sqrtN": 1 / np.sqrt(N)}
    R["open"]["outside_white_limit"] = int(np.sum(np.abs(key("open")) > R["white_limit"]))
    R["closed"]["outside_white_limit"] = int(np.sum(np.abs(key("closed")) > R["white_limit"]))
    R["closed_minus_open_negative"] = int(np.sum(key("closed") - key("open") < 0))
    # 같은 seed의 백색잡음(표준편차 V_STD)으로 v만 바꾼 확인 계산
    W = [one_set(sd, np.random.default_rng(sd).normal(0, V_STD, N)) for sd in SEEDS]
    R["white_noise_check"] = {k: summary([d[k] for d in W]) for k in ("open", "closed", "parts")}
    R["white_noise_check"]["open"]["outside_white_limit"] = int(np.sum(np.abs([d["open"] for d in W]) > R["white_limit"]))
    # v의 이웃 샘플끼리의 상관계수(지연 1)
    R["v_lag1_autocorr"] = summary([np.corrcoef(noise(sd, N)[1:], noise(sd, N)[:-1])[0, 1] for sd in SEEDS])
    R["parts"]["positive_count"] = L(np.sum(key("parts") > 0, 0))
    # 연습문제: 비례 이득 0.5
    X = [one_set(sd, kp=0.5) for sd in SEEDS]
    R["exercise_kp_0_5"] = {"one": {"closed": float(X[0]["closed"]), "share": float(X[0]["share"]), "parts": L(X[0]["parts"])}, **{k: summary([d[k] for d in X]) for k in ("closed", "share")},
                            "closed_poles_abs": L(np.abs(np.roots([1, TRUE[0] + 0.5 * TRUE[2], TRUE[1] + 0.5 * TRUE[3]])))}
    # 지연별 상관계수(평균과 표준편차)
    Lc, Lo = [], []
    for sd in SEEDS:
        v = noise(sd, N); u, _ = closed_loop(r, v)
        Lc.append(lagged(u, v)); Lo.append(lagged(r, v))
    R["lags"] = L(LAGS)
    R["lag_closed"], R["lag_open"] = summary(Lc), summary(Lo)
    R["closed_poles_abs"] = L(np.abs(np.roots([1, TRUE[0] + KP * TRUE[2], TRUE[1] + KP * TRUE[3]])))
    R["plant_poles_abs"] = L(np.abs(np.roots([1, TRUE[0], TRUE[1]])))
    # 그림용 한 벌의 시계열과 500벌 분포
    v = noise(5000, N); u, y = closed_loop(r, v); u0, _ = closed_loop(r, np.zeros(N))
    R["series"] = {"r": L(r), "u": L(u), "u_reference_part": L(u0), "u_noise_part": L(u - u0), "v": L(v)}
    R["dist"] = {"open": L(key("open")), "closed": L(key("closed"))}
    for k in ("open", "closed", "share", "parts", "u_std", "v_std", "white_noise_check", "v_lag1_autocorr", "exercise_kp_0_5"):
        print(k, {i: j for i, j in R[k].items()})
    print("lag 0 index", list(LAGS).index(0), "closed_poles_abs", R["closed_poles_abs"], "plant_poles_abs", R["plant_poles_abs"])
    print("closed_minus_open_negative", R["closed_minus_open_negative"])
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
open("output.txt", "w", encoding="utf-8").write(buf.getvalue())
print(buf.getvalue(), end="")
