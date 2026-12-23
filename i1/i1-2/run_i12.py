"""계단 입력과 무작위 입력으로 추정한 2차 ARX 계수의 비교. 결과를 results.json에 쓴다."""
import json
import numpy as np
from i1_inputs import N, Ts, a, b, p, step_input, random_input, clean_output, noise, regressors, estimate

SE, true = p["noise_e_std"], np.r_[a[1:], b[1:]]
U = {"계단 입력": step_input(), "무작위 입력": random_input()}


def sd(x):
    return np.std(x, axis=0, ddof=1)


def summary(u, T):
    M = int(np.sum(u[1:N - 1] != u[:N - 2]))       # u[k-1]과 u[k-2]가 다른 식의 수
    S, D = T[:, 2] + T[:, 3], T[:, 2] - T[:, 3]
    return {"changes": M, "mean": T.mean(0).tolist(), "std": sd(T).tolist(), "sum_std": float(sd(S)), "diff_std": float(sd(D)),
            "diff_rule": SE / M**0.5, "b1_rule": SE / (2 * M**0.5), "b12_corr": float(np.corrcoef(T[:, 2], T[:, 3])[0, 1]),
            "sum_den_corr": float(np.corrcoef(S, 1 + T[:, 0] + T[:, 1])[0, 1]), "gain_mean": float((S / (1 + T[:, 0] + T[:, 1])).mean()), "gain_std": float(sd(S / (1 + T[:, 0] + T[:, 1])))}


def low_share(u, fmax):                            # 평균을 뺀 입력의 제곱합 가운데 fmax[Hz] 이하의 비율
    F, f = np.abs(np.fft.rfft(u - u.mean()))**2, np.fft.rfftfreq(N, Ts)
    F[1:-1] *= 2                                   # N이 짝수라 마지막 항은 한 번만 센다
    return float(F[f <= fmax].sum() / F.sum())


R = {"true": true.tolist(), "gain_true": float(b.sum() / a.sum()), "v_std_mean": float(np.mean([noise(5000 + i).std() for i in range(500)])), "inputs": {}}
for name, u in U.items():
    T, y0 = estimate(u), clean_output(u)
    r = summary(u, T)
    r.update(y0_std=float(y0.std()), low_share_0p5Hz=low_share(u, 0.5), b1=T[:, 2].tolist(), b2=T[:, 3].tolist(), u=u.tolist(), y0=y0.tolist(),
             y=(y0 + noise(5000)).tolist(), settled=int(np.sum(np.abs(y0[2:] - u[2:]) <= 0.02 * 2)))
    R["inputs"][name] = r
    print(f"[{name}]", {k: np.round(v, 5).tolist() for k, v in r.items() if k not in ("b1", "b2", "u", "y0", "y")})
c, d = R["inputs"].values()
print("표준편차의 비(계단/무작위) a1, a2, b1, b2:", np.round(np.array(c["std"]) / d["std"], 2))
print("참 정상 상태 이득", round(R["gain_true"], 6), " 잡음 v의 표준편차 평균", round(R["v_std_mean"], 3))

# 계단 입력에서 k = 255의 식을 빼면 b1과 b2를 따로 정할 수 있는가
u = U["계단 입력"]
P, Y = regressors(u, clean_output(u) + noise(5000))
keep = np.arange(2, N) != 255
R["rank"] = [int(np.linalg.matrix_rank(P)), int(np.linalg.matrix_rank(P[keep]))]
print("행렬의 계수(rank): 506개 식", R["rank"][0], " k = 255를 뺀 505개 식", R["rank"][1])
R["swap"] = []
for b1, b2 in ((b[1], b[2]), (b[1] + b[2], 0.0), (0.1, b[1] + b[2] - 0.1)):
    e = Y - P @ np.r_[a[1:], b1, b2]
    R["swap"].append({"b1": float(b1), "b2": float(b2), "rms505": float(np.sqrt(np.mean(e[keep]**2))), "err255": float(e[~keep][0])})
    print(f"b1 = {b1:.4f}, b2 = {b2:.4f}: 505개 식의 예측 오차 RMS {R['swap'][-1]['rms505']:.6f}, k = 255의 예측 오차 {R['swap'][-1]['err255']:.4f}")

# 입력을 -1로 끝까지 유지한 경우. b1과 b2는 정할 수 없으므로 a1과 a2의 표준편차만 본다
R["constant_a_std"] = sd(estimate(-np.ones(N)))[:2].tolist()
print("입력을 -1로 유지: a1, a2의 표준편차", np.round(R["constant_a_std"], 4))

# 연습문제: k = 381에서 -1로 되돌리는 계단 입력
u = step_input(); u[381:] = -1
R["exercise"] = summary(u, estimate(u))
print("연습: k = 381에서 -1로 되돌리면", {k: np.round(v, 4).tolist() for k, v in R["exercise"].items()})
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
