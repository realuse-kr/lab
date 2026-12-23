import json
import numpy as np
from scipy.signal import cont2discrete, lfilter

N, M = 200, 30                                   # 훈련 데이터 샘플 수, 오차 계산에서 빼는 앞부분 샘플 수
p = json.load(open("i1_params.json"))
d = np.genfromtxt("i1_data.csv", delimiter=",", names=True)
u, y = d["u"][:N], d["y"][:N]                    # 훈련 데이터: k = 0~199
wn, zeta = p["wn_rad_s"], p["zeta"]
b, a, _ = cont2discrete(([wn**2], [1, 2 * zeta * wn, wn**2]), p["Ts_s"], "zoh")
step = np.ones(100)                              # 계단 입력: 0~4.95 s
true = lfilter(b.ravel(), a, step)               # 참 플랜트의 계단 응답

def rms(x):
    return np.sqrt(np.mean(x**2))

def arx(n):                                      # 차수 n의 계수를 최소제곱으로 구한다
    P = np.array([np.r_[-y[k-n:k][::-1], u[k-n:k][::-1]] for k in range(M, N)])
    c = np.linalg.lstsq(P, y[M:], rcond=None)[0]
    response = lfilter(np.r_[0, c[n:]], np.r_[1, c[:n]], step)
    return rms(y[M:] - P @ c), response          # 훈련 RMS, 모델의 계단 응답

for n in (2, 4, 6, 8, 10, 20, 30):
    train, response = arx(n)
    print(f"차수 {n:2d}: 계수 {2*n:2d}개, 훈련 RMS {train:.4f}, "
          f"계단 응답 RMS 차이 {rms(response - true):.4f}, 4.95 s의 출력 {response[-1]:.3f}")
