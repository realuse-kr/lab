"""I1-8.3 전체 계산. 세 잡음에서 데이터 500벌의 표준오차, 실제 흩어짐, 95% 오차 막대의 포함 벌 수."""
import json
import numpy as np
from scipy.stats import binom
from i1_arx import N, TRUE, e_std
from coverage_i183 import NOISES, monte_carlo

L = lambda x: np.asarray(x, float).tolist()
KEYS = {"ARX 가정": "arx", "ARMAX": "armax", "백색 측정 잡음": "white"}
R = {"names": ["a1", "a2", "b1", "b2"], "true": L(TRUE), "equations": N - 2, "acorr_limit": 1.96 / np.sqrt(N - 2),
     "binom95_interval_of_500": L(binom.interval(0.95, 500, 0.95))}   # 포함 확률이 정확히 0.95일 때 포함 벌 수의 95% 구간

def summary(T, S, F, C):
    m, std, sm = T.mean(0), T.std(0, ddof=1), S.mean(0)
    hit = np.abs(T - TRUE) < 1.96 * S                     # 벌마다 참 계수가 막대 안인지
    return {"e_std": float(e_std(C)), "mean": L(m), "std": L(std), "bias": L(m - TRUE), "se_mean": L(sm),
            "se_min": L(S.min(0)), "se_max": L(S.max(0)), "se_mean_over_std": L(sm / std),
            "bias_over_se_mean": L((m - TRUE) / sm), "bias_over_half_bar": L((m - TRUE) / (1.96 * sm)),
            "cover95_count": L(hit.sum(0)), "cover95_around_mean_count": L(np.sum(np.abs(T - m) < 1.96 * S, 0)),
            "min": L(T.min(0)), "max": L(T.max(0)), "acorr_flagged_sets": int(F.sum()),
            "flagged_sets_cover95_count": L(hit[F].sum(0)), "unflagged_sets_cover95_count": L(hit[~F].sum(0))}

for name, C in NOISES.items():
    T, S, F = monte_carlo(C)
    k = KEYS[name]
    R[k] = summary(T, S, F, C)
    if F.sum() < 100:
        R[k]["flagged_seeds"] = [5000 + int(i) for i in np.flatnonzero(F)]
    R[k]["seed5000_theta"], R[k]["seed5000_se"] = L(T[0]), L(S[0])
    R[k]["seed5000_distance_over_se"] = L((T[0] - TRUE) / S[0])
    R[k]["first40_a1"], R[k]["first40_a1_se"] = L(T[:40, 0]), L(S[:40, 0])
    R[k]["first40_a1_cover"] = int(np.sum(np.abs(T[:40, 0] - TRUE[0]) < 1.96 * S[:40, 0]))

# 연습문제: PRBS를 4번 되풀이한 데이터(2,032샘플) 500벌
R["exercise_periods4"] = {}
for name, C in NOISES.items():
    T, S, F = monte_carlo(C, periods=4)
    R["exercise_periods4"][KEYS[name]] = summary(T, S, F, C)

for k, x in R.items():
    if isinstance(x, dict):
        print(k)
        for i, j in x.items():
            if not i.startswith("first40") and not isinstance(j, dict):
                print(" ", i, j)
            elif isinstance(j, dict):
                print(" ", i, {p: q for p, q in j.items() if p in ("se_mean", "std", "se_mean_over_std", "bias", "cover95_count", "cover95_around_mean_count", "acorr_flagged_sets")})
    else:
        print(k, x)
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
