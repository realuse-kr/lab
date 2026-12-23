"""차수 1~30의 훈련 오차와 검증 오차, 잡음의 형태를 바꾼 비교. 결과를 results.json에 쓴다."""
import json
import numpy as np
from scipy.signal import cont2discrete, lfilter

p = json.load(open("i1_params.json", encoding="utf-8"))
d = np.genfromtxt("i1_data.csv", delimiter=",", names=True)
u, y, y0 = d["u"], d["y"], d["y_noise_free"]
b, a, _ = cont2discrete(([p["wn_rad_s"]**2], [1, 2 * p["zeta"] * p["wn_rad_s"], p["wn_rad_s"]**2]), p["Ts_s"], "zoh")
b, START, NMAX, SEEDS = b.ravel(), 30, 30, range(1000, 1300)
TR, VA = slice(0, 200), slice(200, 400)

def rms(x):
    return float(np.sqrt(np.mean(x**2)))

def lags(x, n):                                    # 열: x[k-1], ..., x[k-n]
    return np.column_stack([x[START - i:len(x) - i] for i in range(1, n + 1)])

def scan(u, y, tr=TR, va=VA):                      # 차수마다 계수, 훈련 예측 오차, 검증 예측 오차
    full = [(np.hstack([-lags(y[s], NMAX), lags(u[s], NMAX)]), y[s][START:]) for s in (tr, va)]
    out = []
    for n in range(1, NMAX + 1):
        c = np.r_[0:n, NMAX:NMAX + n]
        th = np.linalg.lstsq(full[0][0][:, c], full[0][1], rcond=None)[0]
        out.append([th] + [t - X[:, c] @ th for X, t in full])
    return out

def lag1(r):                                       # 1샘플 떨어진 예측 오차의 자기상관
    return float(r[1:] @ r[:-1] / (r @ r))

S = scan(u, y)
train, valid = [rms(s[1]) for s in S], [rms(s[2]) for s in S]
one = np.ones(100)                                 # 단위 계단 입력, 100샘플(5초)
true_step = lfilter(b, a, one)
step = [rms(lfilter(np.r_[0, s[0][n:]], np.r_[1, s[0][:n]], one) - true_step) for n, s in enumerate(S, 1)]
v = y - y0
e = v - p["noise_ar1"] * np.r_[0, v[:-1]]          # 색잡음을 만든 백색잡음 e를 되돌려 구한다
e_rms = rms(e[30:200]), rms(e[230:400])
best = int(np.argmin(valid)) + 1
print("차수  훈련 오차  검증 오차  최소 대비[%]  계단 응답 차이")
for n in range(1, NMAX + 1):
    print(f"{n:3d}   {train[n-1]:.5f}   {valid[n-1]:.5f}   {100 * (valid[n-1] / min(valid) - 1):6.2f}       {step[n-1]:.4f}")
print(f"검증 오차가 가장 작은 차수 {best}, 훈련 오차가 매번 줄었나 {bool(np.all(np.diff(train) < 0))}")
print(f"e의 RMS: 훈련 구간 {e_rms[0]:.4f}, 검증 구간 {e_rms[1]:.4f}")
print(f"훈련 오차가 훈련 구간 e의 RMS보다 작은 차수: {[n for n in range(1, 31) if train[n-1] < e_rms[0]]}")
print(f"검증 오차가 검증 구간 e의 RMS보다 작은 차수: {[n for n in range(1, 31) if valid[n-1] < e_rms[1]]}")
ac = {n: lag1(S[n-1][1]) for n in (2, 8)}
print("훈련 예측 오차의 1샘플 자기상관:", {n: round(r, 3) for n, r in ac.items()})
print("A(q)/(1-0.8q^-1)의 앞 계수:", np.round(lfilter(a, [1, -p["noise_ar1"]], np.r_[1, np.zeros(4)]), 3))

noise = {}
for name, den in (("색잡음 v[k] = 0.8 v[k-1] + e[k]", [1, -p["noise_ar1"]]), ("ARX 가정에 맞는 잡음 A(q)v = e", a)):
    pick, curve, v_std = [], [], []
    for seed in SEEDS:                             # 플랜트와 입력은 같고 e만 새로 뽑는다
        vv = lfilter([1.0], den, np.random.default_rng(seed).normal(0, p["noise_e_std"], p["N"]))
        w = [rms(s[2]) for s in scan(u, y0 + vv)]
        pick.append(int(np.argmin(w)) + 1); curve.append(w); v_std.append(vv.std())
    count = [pick.count(n) for n in range(1, NMAX + 1)]
    noise[name] = {"count": count, "median": float(np.median(pick)), "mean_valid": np.mean(curve, 0).tolist(), "v_std": float(np.mean(v_std))}
    print(f"[{name}] 300회: 고른 차수의 횟수 {({n: c for n, c in enumerate(count, 1) if c})}, 중앙값 {np.median(pick):.0f}, v의 표준편차 평균 {np.mean(v_std):.2f}")

w = [rms(s[2]) for s in scan(u, y, VA, TR)]        # 연습문제: 두 구간의 역할을 바꾼다
print(f"연습: 뒤 200개로 훈련하고 앞 200개로 검증하면 차수 {int(np.argmin(w)) + 1}, 검증 오차 {min(w):.4f}")
json.dump({"order": list(range(1, 31)), "train": train, "valid": valid, "step": step, "best": best, "e_rms_train": e_rms[0], "e_rms_valid": e_rms[1],
           "lag1_train": ac, "noise": noise, "swap": {"best": int(np.argmin(w)) + 1, "valid": w}},
          open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
