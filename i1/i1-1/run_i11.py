"""본문과 그림에 쓴 값을 모두 계산해 results.json에 저장한다."""
import json
import numpy as np
from scipy.signal import cont2discrete, lfilter

N, M, ORDERS, SETS = 200, 30, range(1, 31), 200
p = json.load(open("i1_params.json", encoding="utf-8"))
d = np.genfromtxt("i1_data.csv", delimiter=",", names=True)
u, y, y0 = d["u"][:N], d["y"][:N], d["y_noise_free"][:N]
wn, zeta, r, s = p["wn_rad_s"], p["zeta"], p["noise_ar1"], p["noise_e_std"]
b, a, _ = cont2discrete(([wn**2], [1, 2 * zeta * wn, wn**2]), p["Ts_s"], "zoh")
b, step = b.ravel(), np.ones(100)
true = lfilter(b, a, step)

def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))

def arx(y, n):
    P = np.array([np.r_[-y[k-n:k][::-1], u[k-n:k][::-1]] for k in range(M, N)])
    c = np.linalg.lstsq(P, y[M:], rcond=None)[0]
    return rms(y[M:] - P @ c), lfilter(np.r_[0, c[n:]], np.r_[1, c[:n]], step), c

R = {"step_true": true.round(6).tolist(), "orders": {}}
for n in ORDERS:
    tr, st, c = arx(y, n)
    R["orders"][n] = {"coef": 2 * n, "train_rms": tr, "step_rms": rms(st - true), "step_last": float(st[-1]),
                      "pole_max": float(abs(np.roots(np.r_[1, c[:n]])).max()), "step": st.round(6).tolist()}
O = R["orders"]
tr, sd = [O[n]["train_rms"] for n in ORDERS], [O[n]["step_rms"] for n in ORDERS]
print("훈련 RMS가 차수마다 줄어드는가:", all(np.diff(tr) < 0))
print("계단 응답 RMS 차이가 가장 작은 차수:", int(np.argmin(sd)) + 1)
print("앞 차수보다 계단 응답 RMS 차이가 줄어든 차수(9 이상):", [n for n in range(9, 31) if sd[n-1] < sd[n-2]])
print(f"8차에서 20차로: 훈련 RMS {tr[7]:.4f} -> {tr[19]:.4f} ({100*(tr[19]/tr[7]-1):.1f}%), "
      f"계단 응답 RMS 차이 {sd[7]:.4f} -> {sd[19]:.4f} ({sd[19]/sd[7]:.2f}배)")
print("극점의 최대 크기가 1을 넘는 차수:", [n for n in ORDERS if O[n]["pole_max"] > 1], f"(30차 {O[30]['pole_max']:.4f})")

v = y - y0                                         # 색잡음. 가상 데이터라서 알 수 있다
e = v[1:] - r * v[:-1]                             # 백색잡음 e[1]~e[199]
R["e_rms"] = rms(e[M-1:])                          # k = 30~199
R["first_order_below_e"] = next(n for n in ORDERS if O[n]["train_rms"] < R["e_rms"])
print(f"같은 170개 샘플에서 백색잡음 e의 RMS = {R['e_rms']:.4f}, 훈련 RMS가 이보다 작아지는 첫 차수 = {R['first_order_below_e']}")

R["noise_free_step_rms_max_order2to30"] = max(rms(arx(y0, n)[1] - true) for n in range(2, 31))
print(f"잡음 없는 출력으로 구한 2~30차 모델의 계단 응답 RMS 차이: 가장 큰 값 {R['noise_free_step_rms_max_order2to30']:.1e}")

# 같은 입력과 e로, 잡음이 ARX 모델의 가정(백색 e)과 맞는 출력을 만들어 색잡음의 영향을 확인한다
ee = np.r_[v[0], e]
yw = lfilter(b, a, u) + lfilter([1.0], a, ee)
R["white_e_step_rms"] = {n: rms(arx(yw, n)[1] - true) for n in (2, 8, 20)}
print("잡음이 백색 e인 ARX 데이터의 계단 응답 RMS 차이:", {n: round(x, 4) for n, x in R["white_e_step_rms"].items()})

T, S = np.zeros((SETS, 30)), np.zeros((SETS, 30))  # 입력은 같고 잡음만 새로 만든 데이터 200벌(seed 1000~1199)
for i in range(SETS):
    yy = lfilter(b, a, u) + lfilter([1.0], [1.0, -r], np.random.default_rng(1000 + i).normal(0, s, N))
    for n in ORDERS:
        t, st, _ = arx(yy, n)
        T[i, n-1], S[i, n-1] = t, rms(st - true)
R["sets"] = {"count": SETS, "train20_below_train8": int((T[:, 19] < T[:, 7]).sum()),
             "step20_above_step8": int((S[:, 19] > S[:, 7]).sum()),
             "median_step_rms": {n: float(np.median(S[:, n-1])) for n in (8, 20)}}
print("잡음만 새로 만든 데이터 200벌:", json.dumps(R["sets"], ensure_ascii=False))
json.dump(R, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
