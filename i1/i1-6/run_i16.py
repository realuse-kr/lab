"""본문과 그림의 값을 모두 계산해 results.json에 쓴다."""
import json
import numpy as np
from scipy.signal import lfilter
from i1_arx import N, V_STD, a, b, clean_output, noise, p, prbs_input
from i1_orders import fit_order, mean_square, random_input
from select_order_i16 import ORDERS, START, smallest_within, validation_rms

M, REPEAT, SEED, VAL_SEED = len(ORDERS), p["repeats"], p["noise_first_seed"], 6000
u, uv = prbs_input(), random_input(2, N)
y0, yv0 = clean_output(u), clean_output(uv)
step = np.r_[0.0, np.ones(100)]                          # 0.05초에 0에서 1로 바뀐다. 5초까지 101개
step_true = lfilter(b, a, step)
count = lambda x: np.bincount(x, minlength=M + 1)[1:].tolist()
rms_all = lambda x: np.sqrt(np.mean(x, 0)).tolist()      # 제곱 평균을 500벌에서 평균한 뒤 제곱근
R = {"samples": N - START, "repeats": REPEAT, "clean_std": {"train": float(y0.std()), "val": float(yv0.std())}}

for name, C in (("arx", [1.0]), ("white", a)):
    TR, VA, SE = (np.zeros((REPEAT, M)) for _ in range(3))   # 훈련, 검증, 계단 응답 차이의 제곱 평균
    for i in range(REPEAT):
        y, yv = y0 + noise(SEED + i, N, C), yv0 + noise(VAL_SEED + i, N, C)
        for n in ORDERS:
            t = fit_order(u, y, n, START)
            TR[i, n-1] = mean_square(t, u, y, n, START)
            VA[i, n-1] = mean_square(t, uv, yv, n, START)
            SE[i, n-1] = np.mean((lfilter(np.r_[0, t[n:]], np.r_[1, t[:n]], step) - step_true) ** 2)
        if i == 0:
            assert np.array_equal(np.sqrt(VA[0]), validation_rms(u, y, uv, yv))
    V = np.sqrt(VA)
    over2 = 100 * (V[:, 1] / V.min(1) - 1)                # 2차의 검증 RMS가 최솟값보다 큰 정도 [%]
    lowest = np.array([smallest_within(v, 0) for v in V])
    rule = np.array([smallest_within(v, 0.01) for v in V])
    picked = lambda o: float(np.sqrt(np.median(SE[np.arange(REPEAT), o - 1])))
    R[name] = {
        "one": {"train": np.sqrt(TR[0]).tolist(), "val": V[0].tolist(), "lowest": int(lowest[0]), "rule1pct": int(rule[0]), "step": np.sqrt(SE[0]).tolist()},
        "train_rms": rms_all(TR), "val_rms": rms_all(VA), "lowest_count": count(lowest), "rule1pct_count": count(rule),
        "train_never_rises": bool(np.all(np.diff(TR, axis=1) <= 0)),
        "order2_over_lowest_pct": {"max": float(over2.max()), "sets_over_0.5": int(np.sum(over2 > 0.5))},
        "step_median": np.sqrt(np.median(SE, 0)).tolist(),
        "step_median_picked": {"lowest": picked(lowest), "rule1pct": picked(rule), "order2": picked(np.full(REPEAT, 2))},
        "step_8_smaller_than_2": int(np.sum(SE[:, 7] < SE[:, 1])),
    }
    q = R[name]
    print(f"[{name}] 500벌의 RMS")
    for n in ORDERS:
        print(f"  {n:2d}차  훈련 {q['train_rms'][n-1]:.4f}  검증 {q['val_rms'][n-1]:.4f}  계단 응답 차이의 중앙값 {q['step_median'][n-1]:.4f}"
              f"  최소로 고름 {q['lowest_count'][n-1]:3d}벌  1% 기준으로 고름 {q['rule1pct_count'][n-1]:3d}벌")
    print("  훈련 오차가 차수를 올려도 커진 적 없음:", q["train_never_rises"])
    print("  2차의 검증 RMS가 최솟값보다 큰 정도[%]:", q["order2_over_lowest_pct"])
    print("  계단 응답 차이가 8차에서 2차보다 작은 데이터:", q["step_8_smaller_than_2"], "벌")
    print("  고른 차수의 계단 응답 차이(중앙값):", q["step_median_picked"])

# 플랜트의 계수를 그대로 둔 n차 ARX 모델: A(q)P(q)와 B(q)P(q)를 계수로 쓴다. P(q)는 1로 시작하는 n-2차 다항식.
# 백색 측정 잡음 e가 더해진 데이터의 예측 오차는 A(q)P(q)e이고, 그 표준편차가 가장 작은 P를 최소제곱으로 찾는다.
R["white_exact_plant"] = {}
for n in range(2, 41):
    col = np.array([np.r_[np.zeros(j), a, np.zeros(n - 2 - j)] for j in range(n - 1)]).T
    P = np.linalg.lstsq(col[:, 1:], -col[:, 0], rcond=None)[0] if n > 2 else np.array([])
    R["white_exact_plant"][n] = float(V_STD * np.linalg.norm(col @ np.r_[1.0, P]))
print("플랜트의 계수를 그대로 둔 n차 ARX 모델의 예측 오차 표준편차(백색 측정 잡음, 이론값)")
print("  " + "  ".join(f"{n}차 {R['white_exact_plant'][n]:.4f}" for n in (2, 3, 5, 8, 13, 20, 40)))
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1)
