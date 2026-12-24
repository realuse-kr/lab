"""I1-11 전체 계산. 상태공간 모델과 전달함수의 단위 계단 응답, 고윳값과 극점, 상태 좌표를 바꾼 모델."""
import json
import numpy as np
from scipy.linalg import expm
from scipy.signal import lfilter, ss2tf
from i1_arx import Ts, a, b, wn, zeta
from i1_subspace import plant_ss
from statespace_i111 import simulate

L = lambda x: np.asarray(x, float).tolist()
cplx = lambda z: [L(np.real(z)), L(np.imag(z))]
A, B, C, D = plant_ss()
Ac = np.array([[0.0, 1.0], [-wn**2, -2 * zeta * wn]])          # i1_subspace.plant_ss와 같은 연속 시간 A
u = np.ones(100)                                                # k = 0부터 1, 그 전에는 0
y_ss, X = simulate(A, B, C, D, u)
y_tf = lfilter(b, a, u)
T = np.array([[1.0, 0.5], [0.0, 2.0]])
Ti = np.linalg.inv(T)
A2, B2, C2 = T @ A @ Ti, T @ B, C @ Ti
y_T, XT = simulate(A2, B2, C2, D, u)

eig = np.linalg.eigvals(A)
eig_c = np.linalg.eigvals(Ac)
order = lambda z: z[np.argsort(-np.imag(z))]                    # 허수부가 양수인 것부터
num1, den1 = ss2tf(A, B, C, D)
num2, den2 = ss2tf(A2, B2, C2, D)
x2_diff = (y_ss[2:] - y_ss[:-2]) / (2 * Ts)                     # 출력의 중심 차분, k = 1~98
k_peak = int(np.argmax(y_ss))

R = {"Ts": Ts, "samples": len(u), "A": L(A), "B": L(B), "C": L(C), "D": L(D), "Ac": L(Ac),
     "expm_minus_A_max": float(np.abs(expm(Ac * Ts) - A).max()),
     "eig": cplx(order(eig)), "eig_abs": L(np.abs(order(eig))), "eig_angle_rad": L(np.angle(order(eig))),
     "eig_continuous": cplx(order(eig_c)), "exp_eig_continuous_minus_eig_max": float(np.abs(order(np.exp(eig_c * Ts)) - order(eig)).max()),
     "exp_minus_zeta_wn_Ts": float(np.exp(-zeta * wn * Ts)),
     "tf_a": L(a), "tf_b": L(b), "tf_poles": cplx(order(np.roots(a))),
     "eig_minus_tf_poles_max": float(np.abs(order(eig) - order(np.roots(a))).max()),
     "ss2tf": {"num": L(num1[0]), "den": L(den1), "num_minus_b_max": float(np.abs(num1[0] - b).max()), "den_minus_a_max": float(np.abs(den1 - a).max())},
     "y_ss": L(y_ss), "y_tf": L(y_tf), "max_diff_ss_tf": float(np.abs(y_ss - y_tf).max()),
     "float_eps": float(np.finfo(float).eps),
     "y_first": L(y_ss[:3]), "peak": float(y_ss[k_peak]), "peak_k": k_peak, "peak_time_s": float(k_peak * Ts),
     "final_y": float(y_ss[-1]), "X": L(X), "x_final": L(X[-1]), "x1_minus_y_max": float(np.abs(X[:, 0] - y_ss).max()),
     "x2_around_peak": {"k": [k_peak - 1, k_peak, k_peak + 1], "x2": L(X[k_peak - 1:k_peak + 2, 1])},
     "x2_minus_central_difference_max": float(np.abs(X[1:-1, 1] - x2_diff).max()),
     "x2_minus_central_difference_max_k": int(np.argmax(np.abs(X[1:-1, 1] - x2_diff))) + 1,
     "x2_max": float(X[:, 1].max()), "x2_max_k": int(np.argmax(X[:, 1])), "x2_min": float(X[:, 1].min()),
     "transformed": {"T": L(T), "A": L(A2), "B": L(B2), "C": L(C2), "y": L(y_T), "max_diff_tf": float(np.abs(y_T - y_tf).max()),
                     "max_diff_ss": float(np.abs(y_T - y_ss).max()), "X": L(XT), "x_final": L(XT[-1]),
                     "x1_max": float(XT[:, 0].max()), "x2_max": float(XT[:, 1].max()), "x2_min": float(XT[:, 1].min()),
                     "X_minus_TX_max": float(np.abs(XT - X @ T.T).max()), "eig": cplx(order(np.linalg.eigvals(A2))),
                     "eig_minus_A_eig_max": float(np.abs(order(np.linalg.eigvals(A2)) - order(eig)).max()),
                     "ss2tf_num_minus_b_max": float(np.abs(num2[0] - b).max()), "ss2tf_den_minus_a_max": float(np.abs(den2 - a).max())}}

# 연습문제: 두 상태의 순서를 바꾸는 T
Te = np.array([[0.0, 1.0], [1.0, 0.0]])
Tei = np.linalg.inv(Te)
y_e, X_e = simulate(Te @ A @ Tei, Te @ B, C @ Tei, D, u)
R["exercise"] = {"T": L(Te), "A": L(Te @ A @ Tei), "B": L(Te @ B), "C": L(C @ Tei), "max_diff_tf": float(np.abs(y_e - y_tf).max()),
                 "x_final": L(X_e[-1])}
for k, v in R.items():
    if k in ("y_ss", "y_tf", "X"):
        continue
    if isinstance(v, dict):
        v = {i: j for i, j in v.items() if i not in ("y", "X")}
    print(k, v)
json.dump(R, open("results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
