"""I1-11.2 전체 계산. 잡음 없는 데이터, seed 5000 한 벌, 두 잡음의 500벌, 연습문제. results.json을 쓴다."""
import json
import numpy as np
from scipy.signal import ss2tf
from i1_arx import N, TRUE, a, clean_output, e_std, noise, prbs_input
from i1_subspace import I_ROWS, hankel, n4sid, oblique, plant_ss
from subspace_i1112 import summary

L = lambda x: np.asarray(x, float).tolist()
CX = lambda z: [float(z.real), float(z.imag)]
NOISES = (("arx", (1.0,)), ("white", tuple(a)))       # ARX 가정 잡음, 백색 측정 잡음
SEEDS = range(5000, 5500)
u = prbs_input()
y0 = clean_output(u)
At, Bt, Ct, Dt = plant_ss()
tp, tg = summary(At, Bt, Ct, Dt)
i, j = I_ROWS, N - 2 * I_ROWS + 1
R = {"block_rows": i, "columns": j, "hankel_shape": [2 * i, j],
     "true": {"A": L(At), "B": L(Bt[:, 0]), "C": L(Ct[0]), "D": float(Dt.item()), "pole": CX(tp), "pole_abs": float(abs(tp)),
              "gain": tg, "tf_den": L(np.r_[1, TRUE[:2]]), "tf_num": L(np.r_[0, TRUE[2:]])},
     "e_std": {k: float(e_std(C)) for k, C in NOISES}}


def model(A, B, C, D):
    p, g = summary(A, B, C, D)
    num, den = ss2tf(A, B, C, D)
    return {"A": L(A), "B": L(B[:, 0]), "C": L(C[0]), "D": float(D.item()), "pole": CX(p), "pole_abs": float(abs(p)),
            "gain": g, "tf_den": L(den), "tf_num": L(num[0])}


# 잡음 없는 데이터: 특잇값, 추정 모델, 추정한 상태와 참 상태의 관계
s, A, B, C, D = n4sid(u, y0)
x, X = np.linalg.solve(np.eye(2) - At, Bt[:, 0] * u[0]), []      # 시작 전 입력 u[0]에서 멈춰 있던 상태
for uk in u:
    X.append(x.copy()); x = At @ x + Bt[:, 0] * uk
X = np.array(X).T
U, Y = hankel(u, 0, 2 * i, j), hankel(y0, 0, 2 * i, j)
Wp = np.vstack([U[:i], Y[:i]])
O = oblique(Y[i:], U[i:], Wp)
Wv, sv, _ = np.linalg.svd(O, full_matrices=False)
Xh = np.linalg.pinv(Wv[:, :2] * np.sqrt(sv[:2])) @ O               # 추정한 상태열 x[10] ~ x[498]
T = Xh @ np.linalg.pinv(X[:, i:i + j])
Gt = np.vstack([Ct @ np.linalg.matrix_power(At, r) for r in range(i)])  # 상태를 미래 출력 10개로 바꾸는 행렬
R["noisefree"] = {"sv": L(s), "sv_ratio": L(s / s[0]), "model": model(A, B, C, D),
                  "pole_error_abs": float(abs(summary(A, B, C, D)[0] - tp)),
                  "clean_output_vs_state_max": float(np.abs(Ct[0] @ X - y0).max()),
                  "T": L(T), "state_fit_max": float(np.abs(Xh - T @ X[:, i:i + j]).max()),
                  "A_vs_TAT_inv_max": float(np.abs(A - T @ At @ np.linalg.inv(T)).max()),
                  "oblique_vs_free_response_max": float(np.abs(O - Gt @ X[:, i:i + j]).max()), "oblique_abs_max": float(np.abs(O).max())}

# 비스듬한 투영 = 미래 출력을 [과거 데이터; 미래 입력]으로 최소제곱 근사했을 때 과거 데이터 쪽 몫
y = y0 + noise(5000, N)
U, Y = hankel(u, 0, 2 * i, j), hankel(y, 0, 2 * i, j)
Wp = np.vstack([U[:i], Y[:i]])
Lw = np.linalg.lstsq(np.vstack([Wp, U[i:]]).T, Y[i:].T, rcond=None)[0].T[:, :2 * i]
R["oblique_vs_ls_part_max"] = float(np.abs(oblique(Y[i:], U[i:], Wp) - Lw @ Wp).max())
R["oblique_shape"] = list(Lw.shape[:1]) + [j]

# seed 5000 한 벌, 두 잡음
for k, Cn in NOISES:
    v = noise(5000, N, Cn)
    s, A, B, C, D = n4sid(u, y0 + v)
    R[f"seed5000_{k}"] = {"v_std": float(v.std()), "sv": L(s), "sv_ratio": L(s / s[0]), "model": model(A, B, C, D)}

# 500벌
for k, Cn in NOISES:
    P, S, G, Dd = [], [], [], []
    for sd in SEEDS:
        s, A, B, C, D = n4sid(u, y0 + noise(sd, N, Cn))
        p, g = summary(A, B, C, D)
        P.append(p); S.append(s / s[0]); G.append(g); Dd.append(D.item())
    P, S, G, Dd = np.array(P), np.array(S), np.array(G), np.array(Dd)
    jumps = S[:, :-1] / S[:, 1:]                                   # 이웃한 특잇값의 비(앞 ÷ 뒤)
    sd_ = [float(P.real.std(ddof=1)), float(P.imag.std(ddof=1))]
    bias = [float(P.real.mean() - tp.real), float(P.imag.mean() - tp.imag)]
    R[k] = {"pole_mean": [float(P.real.mean()), float(P.imag.mean())], "pole_std": sd_, "pole_bias": bias,
            "bias_over_std": [bias[0] / sd_[0], bias[1] / sd_[1]],
            "bias_over_se": [float(bias[0] / sd_[0] * np.sqrt(len(P))), float(bias[1] / sd_[1] * np.sqrt(len(P)))],
            "pole_real_minmax": [float(P.real.min()), float(P.real.max())], "pole_imag_minmax": [float(P.imag.min()), float(P.imag.max())],
            "pole_error_abs_max": float(np.abs(P - tp).max()), "pole_abs_mean": float(np.abs(P).mean()),
            "sv_ratio_mean": L(S.mean(0)), "sv2_over_sv3_min": float(jumps[:, 1].min()), "sv2_over_sv3_median": float(np.median(jumps[:, 1])),
            "largest_jump_at_2_count": int(np.sum(np.argmax(jumps, 1) == 1)), "second_largest_jump_max": float(np.sort(jumps, 1)[:, -2].max()),
            "gain_mean": float(G.mean()), "gain_std": float(G.std(ddof=1)), "gain_minmax": [float(G.min()), float(G.max())],
            "D_mean": float(Dd.mean()), "D_std": float(Dd.std(ddof=1)), "D_abs_max": float(np.abs(Dd).max()),
            "poles_real": L(P.real), "poles_imag": L(P.imag)}

# 연습문제: PRBS 4주기(2,032샘플), ARX 가정 잡음 seed 5000
u4 = prbs_input(4)
s, A, B, C, D = n4sid(u4, clean_output(u4) + noise(5000, 4 * N))
R["exercise"] = {"samples": len(u4), "sv_ratio": L(s / s[0]), "sv2_over_sv3": float(s[1] / s[2]), "model": model(A, B, C, D)}

for k, val in R.items():
    print(k, {a_: b_ for a_, b_ in val.items() if not a_.startswith("poles_")} if isinstance(val, dict) else val)
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
