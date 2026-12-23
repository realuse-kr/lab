"""split_i112.py의 함수로 본문과 그림에 쓴 값을 모두 계산해 results.json에 저장한다."""
import json
import numpy as np
from split_i112 import n, rows, errors, shuffle_samples, shuffle_times, train, u, valid, y

rms = lambda x: float(np.sqrt(np.mean(x**2)))
tr, va = map(float, errors(train, valid))
std_tr, std_va = float(y[train].std()), float(y[valid].std())
R = {"order": n, "coefficients": 2 * n, "rows_each": len(train),
     "chronological": {"train_rms": tr, "valid_rms": va, "ratio": va / tr, "train_std": std_tr, "valid_std": std_va,
                       "train_fit": 100 * (1 - tr / std_tr), "valid_fit": 100 * (1 - va / std_va),
                       "valid_fit_if_train_std": 100 * (1 - va / std_tr)}}

# 검증 구간의 처음 시점을 바꿨을 때(200이면 앞쪽 20개 시점의 과거 값에 훈련 구간의 측정값이 들어간다)
R["valid_rms_from_200"] = float(errors(train, np.arange(200, 400))[1])
R["valid_rms_from_220"] = float(errors(train, np.arange(220, 400))[1])

def reused(tr_k, va_k):  # 검증에서 맞힐 출력 가운데 훈련 식에 과거 값이나 맞힐 값으로 들어간 개수
    used = {int(k - i) for k in tr_k for i in range(n + 1)}
    return sum(int(k) in used for k in va_k)

seeds = range(200)
for name, f in (("shuffle_times", shuffle_times), ("shuffle_samples", shuffle_samples)):
    s = np.array([f(i) for i in seeds])
    R[name] = {"seeds": "0~199", "train_mean": float(s[:, 0].mean()), "valid_mean": float(s[:, 1].mean()), "valid_min": float(s[:, 1].min()),
               "valid_max": float(s[:, 1].max()), "valid_std": float(s[:, 1].std()), "valid_below_chronological": int((s[:, 1] < va).sum()),
               "valid_above_own_train": int((s[:, 1] > s[:, 0]).sum()), "valid_rms": s[:, 1].round(6).tolist()}
c = []
for i in seeds:
    k = np.random.default_rng(i).permutation(np.r_[train, valid])
    c.append(reused(k[:170], k[170:]))
R["reused_valid_outputs"] = {"chronological": reused(train, valid), "shuffle_times_mean": float(np.mean(c)),
                             "shuffle_times_min": min(c), "shuffle_times_max": max(c)}
R["y_std_all"] = float(y.std())
R["exercise_swapped"] = dict(zip(("train_rms", "valid_rms"), map(float, errors(valid, train))))
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in R.items():
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a != "valid_rms" or isinstance(b, float)} if isinstance(v, dict) else (round(v, 4) if isinstance(v, float) else v))
