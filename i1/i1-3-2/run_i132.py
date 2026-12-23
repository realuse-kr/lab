"""I1-3.2 전체 계산. 본문과 그림에 쓴 값을 results.json에 저장한다."""
import numpy as np
import json
from scipy.signal import lfilter
from i1_arx import TRUE, N, p, prbs_input, clean_output, noise, e_std, regressors, least_squares

SEED, M = p["noise_first_seed"], p["repeats"]
u = prbs_input(); y0 = clean_output(u); y = y0 + noise(SEED, N)
names = ("a1", "a2", "b1", "b2")
L = lambda x: np.asarray(x).tolist()
sse = lambda P, Y, t: float(np.sum((Y - P @ t) ** 2))
R = {"true": L(TRUE), "N": N, "equations": N - 2, "e_std": e_std([1.0]), "u": L(u[:60]), "y": L(y[:60])}

# 1. 한 번 추정 (seed 5000)
P, Y = regressors(u, y); t = least_squares(u, y); n = len(Y)
R["rows"] = {k: [Y[k-2], *P[k-2]] for k in (28, 29, 30, 31)}
R["estimate"], R["error"], R["error_pct"] = L(t), L(t - TRUE), L(100 * abs(t - TRUE) / abs(TRUE))
R["sse"] = {"estimate": sse(P, Y, t), "true": sse(P, Y, TRUE)}
R["resid_std"] = float(np.sqrt(R["sse"]["estimate"] / (n - 4)))
print(f"식 {n}개, 미지수 4개")
for i, a in enumerate(names):
    print(f"{a}: 참값 {TRUE[i]:.4f}, 추정값 {t[i]:.4f}, 차이 {t[i]-TRUE[i]:+.4f} ({R['error_pct'][i]:.2f}%)")
print(f"잔차 제곱합: 추정값 {R['sse']['estimate']:.5f}, 참 계수 {R['sse']['true']:.5f}")
print(f"잔차의 표준편차 {R['resid_std']:.4f}, e의 표준편차 {R['e_std']:.4f}")

# 2. 정규방정식
A, B = P.T @ P, P.T @ Y; nt = np.linalg.solve(A, B)
R["normal"] = {"PtP": L(A), "PtY": L(B), "max_diff": float(abs(nt - t).max()), "PtR_max": float(abs(P.T @ (Y - P @ t)).max()),
               "cond_P": float(np.linalg.cond(P)), "cond_PtP": float(np.linalg.cond(A))}
print("PtP =\n", A.round(2), "\nPtY =", B.round(2))
print(f"lstsq와 차이 1e-12 미만: {R['normal']['max_diff'] < 1e-12}, Pt(잔차)의 최대 크기 1e-10 미만: {R['normal']['PtR_max'] < 1e-10}")
print(f"조건수: P {R['normal']['cond_P']:.1f}, PtP {R['normal']['cond_PtP']:.1f}")

# 3. 잡음 없는 데이터
c = least_squares(u, y0); R["clean"] = {"estimate": L(c), "max_diff": float(abs(c - TRUE).max())}
print(f"잡음 없는 데이터: {c.round(6)}, 참값과 차이 1e-12 미만: {R['clean']['max_diff'] < 1e-12}")

# 4. 부호와 열 순서를 틀린 P. 계수를 a1, a2, b1, b2로 읽었을 때의 극점과 계단 응답
step = lambda q, k=41: lfilter([0, q[2], q[3]], [1, q[0], q[1]], np.ones(k))
R["mistakes"] = {}
for name, order, sign in (("맞는 P", [0, 1, 2, 3], 1), ("과거 출력의 부호를 안 바꿈", [0, 1, 2, 3], -1),
                          ("과거 출력 두 열을 바꿈", [1, 0, 2, 3], 1), ("과거 입력 두 열을 바꿈", [0, 1, 3, 2], 1)):
    row = []
    for yy in (y, y0):
        Q, Z = regressors(u, yy); Q = Q[:, order] * [sign, sign, 1, 1]
        w = np.linalg.lstsq(Q, Z, rcond=None)[0]; row.append((w, sse(Q, Z, w)))
    w = row[0][0]; pole = float(abs(np.roots([1, w[0], w[1]])).max())
    R["mistakes"][name] = {"estimate": L(w), "sse": row[0][1], "pole_max": pole, "clean_estimate": L(row[1][0]),
                           "step_max_diff": float(abs(step(w) - step(t)).max()) if pole < 1 else None}
    print(f"{name}: {w.round(4)}, 잔차 제곱합 {row[0][1]:.5f}, 극점의 최대 크기 {pole:.4f}, 잡음 없는 데이터 {row[1][0].round(4)}")
print(f"과거 입력 두 열을 바꿨을 때 계단 응답(41샘플)의 최대 차이 {R['mistakes']['과거 입력 두 열을 바꿈']['step_max_diff']:.5f}")

# 5. 잡음을 새로 뽑아 500번 반복
T, S = [], []
for i in range(M):
    yi = y0 + noise(SEED + i, N); Pi, Yi = regressors(u, yi); ti = least_squares(u, yi)
    T.append(ti); S.append(np.sqrt(sse(Pi, Yi, ti) / (n - 4)))
T, S = np.array(T), np.array(S); sd = T.std(0, ddof=1); d = T.mean(0) - TRUE; se = sd / np.sqrt(M)
R["mc"] = {"estimates": L(T), "mean": L(T.mean(0)), "std": L(sd), "mean_minus_true": L(d), "mean_se": L(se), "ratio": L(d / se),
           "std_pct": L(100 * sd / abs(TRUE)), "within_1std": L((abs(T - TRUE) < sd).mean(0)),
           "resid_std_mean": float(S.mean()), "resid_std_p5_p95": L(np.percentile(S, [5, 95]))}
for i, a in enumerate(names):
    print(f"{a}: 평균 {T.mean(0)[i]:.4f}, 평균-참값 {d[i]:+.6f}, 표준오차 {se[i]:.6f}, 비 {d[i]/se[i]:+.2f}, 표준편차 {sd[i]:.4f} (참값의 {R['mc']['std_pct'][i]:.2f}%), 참값에서 표준편차 이내 {R['mc']['within_1std'][i]:.1%}")
print(f"잔차의 표준편차 500개: 평균 {S.mean():.4f}, 5~95% {np.percentile(S, 5):.4f}~{np.percentile(S, 95):.4f}")

# 6. 연습문제: 앞 254샘플만 쓴 추정
h = least_squares(u[:254], y[:254]); R["exercise_254"] = L(h); print("앞 254샘플의 추정값", h.round(4))
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
